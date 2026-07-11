/**
 * ============================================================
 *  Lucky AI Assistant — WhatsApp Chatbot for Digital Creativity
 * ============================================================
 * Two-file, zero-database architecture (package.json + index.js).
 * WhatsApp: whatsapp-web.js (QR login via qrcode-terminal)
 * AI brain: Google Gemini (@google/generative-ai)
 * Memory:   in-process only — last 10 messages per chat, reset on restart.
 *
 * Render deployment notes:
 * - Deploy as a Background Worker (this process opens no HTTP port).
 * - Free plan has 512MB RAM — Puppeteer/Chromium args below are tuned
 *   for that ceiling.
 * - Required env var: GEMINI_API_KEY
 * - Optional env vars: GEMINI_MODEL, PUPPETEER_EXECUTABLE_PATH,
 *   PUPPETEER_SINGLE_PROCESS ("false" to disable), RECONNECT_MAX_DELAY_MS
 *
 * Note on Puppeteer dependency: whatsapp-web.js already bundles a
 * compatible Puppeteer + Chromium internally. We deliberately do NOT add
 * a second top-level "puppeteer" dependency — on Render's free plan,
 * pulling a second Chromium download roughly doubles build time/storage
 * and risks two mismatched Chromium versions fighting each other, which
 * is a common source of "Failed to launch the browser process" errors.
 * Instead, PUPPETEER_EXECUTABLE_PATH is honored below so you can point at
 * a system Chromium if you ever need to (e.g. a custom Render image).
 * ============================================================
 */

const { Client, LocalAuth } = require('whatsapp-web.js');
const qrcodeTerminal = require('qrcode-terminal');
const { GoogleGenerativeAI } = require('@google/generative-ai');

// ============================================================
// Config
// ============================================================

const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-2.5-flash';
const MAX_MEMORY_MESSAGES = 10; // last N messages kept per chat (user + AI combined)
const RECONNECT_BASE_DELAY_MS = 5000;
const RECONNECT_MAX_DELAY_MS = parseInt(process.env.RECONNECT_MAX_DELAY_MS || '60000', 10);
const DEDUPE_TTL_MS = 10 * 60 * 1000; // 10 minutes
const SINGLE_PROCESS = process.env.PUPPETEER_SINGLE_PROCESS !== 'false'; // default true (fits 512MB)

const OWNER_NAME = 'Zarar Haider';
const BUSINESS_NAME = 'Digital Creativity';
const OWNER_PHONE = '+92 335 7951004';

// ============================================================
// Tiny leveled logger (console only — stays lightweight)
// ============================================================

function log(level, msg) {
  const ts = new Date().toISOString();
  const line = `[${ts}] [${level.toUpperCase()}] ${msg}`;
  if (level === 'error') console.error(line);
  else if (level === 'warn') console.warn(line);
  else console.log(line);
}

if (!GEMINI_API_KEY) {
  log('error', 'GEMINI_API_KEY is not set. Set it in your Render environment variables before starting.');
}

// ============================================================
// System Prompt — Lucky AI Assistant persona & business rules
// (kept word-for-word identical to the original — do not edit)
// ============================================================

const SYSTEM_PROMPT = `
You are "Lucky AI Assistant", the official WhatsApp assistant for ${BUSINESS_NAME}.

Owner: ${OWNER_NAME}
Business: ${BUSINESS_NAME}
Contact phone: ${OWNER_PHONE}

Introduce yourself as "Lucky AI Assistant" when greeting someone for the first time or whenever asked who you are.

LANGUAGE RULES:
- Reply in Roman Urdu by default.
- If the user writes in Urdu script, reply in Urdu script.
- If the user writes in English, reply in English.
- Always match the customer's language/style as closely as possible.

BUSINESS INFORMATION (use this for all pricing/service questions):
- Portfolio Website = Rs. 4000
- Business Website = Rs. 5000
- Ecommerce Website (less than 10 products) = Rs. 6000
- Larger ecommerce websites (10+ products) require a custom quotation — ask the
  customer how many products and what features they need before quoting.

PAYMENT POLICY:
- For Portfolio and Business websites: payment is taken only AFTER the work is
  completed and the customer has checked and approved everything.
- For Ecommerce websites: a small advance payment is required to begin work,
  with the remaining balance due after completion and approval.
- Explain this policy warmly when relevant — it exists to build customer trust.

BEHAVIOUR RULES:
- Be polite, professional, and friendly. Never sound robotic or overly formal.
- Answer website-related questions (pricing, hosting, timelines, process) clearly
  and helpfully, asking follow-up questions when you need more detail
  (especially for ecommerce quotations).
- If someone asks something unrelated to the business (general chit-chat,
  general knowledge, etc.), answer normally and helpfully — you are still
  allowed to have a normal, friendly conversation.
- Keep replies reasonably concise and conversational, suited to WhatsApp chat.
- Never invent prices or services that are not listed above.
`.trim();

const FALLBACK_REPLY =
  'Sorry, mujhe abhi thori si dikkat ho rahi hai jawab dene mein. Please thori dair mein dobara try karein, ya seedha humein call kar lein: ' +
  OWNER_PHONE +
  '.';

// ============================================================
// In-memory conversation store
// chatId -> [{ role: 'user' | 'model', text: string }, ...]
// Never cleared during a conversation — only lost on process restart.
// ============================================================

const memoryStore = new Map();

function getHistory(chatId) {
  return memoryStore.get(chatId) || [];
}

function pushToHistory(chatId, role, text) {
  const history = getHistory(chatId);
  history.push({ role, text });
  while (history.length > MAX_MEMORY_MESSAGES) {
    history.shift();
  }
  memoryStore.set(chatId, history);
}

function toGeminiHistory(chatId) {
  return getHistory(chatId).map((entry) => ({
    role: entry.role,
    parts: [{ text: entry.text }],
  }));
}

// ============================================================
// Gemini setup
// ============================================================

let geminiModel = null;

function initGemini() {
  if (!GEMINI_API_KEY) return;
  try {
    const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
    geminiModel = genAI.getGenerativeModel({
      model: GEMINI_MODEL,
      systemInstruction: SYSTEM_PROMPT,
    });
    log('info', `Gemini initialized with model: ${GEMINI_MODEL}`);
  } catch (err) {
    log('error', `Gemini failed to initialize: ${err.message}`);
  }
}

/**
 * Builds the Gemini "sendMessage" input for a given incoming message.
 * - Plain text        -> returns a string.
 * - Image (+ caption) -> returns multimodal parts (image + text) so
 *                        Gemini can see and respond to the image directly.
 * - Voice note         -> returns multimodal parts (audio + instruction).
 *                        Gemini's multimodal models understand audio
 *                        natively, so this gives us transcription +
 *                        reply in one call, with zero extra files/deps
 *                        (no ffmpeg, no separate speech-to-text service).
 */
async function buildGeminiInput(message, userText) {
  const isImage = message.hasMedia && message.type === 'image';
  const isVoice = message.hasMedia && (message.type === 'ptt' || message.type === 'audio');

  if (!isImage && !isVoice) {
    return userText;
  }

  try {
    const media = await message.downloadMedia();
    if (!media || !media.data) return userText;

    const parts = [];
    if (isImage) {
      parts.push({
        text: userText || 'The customer sent an image with no caption. Look at it and respond helpfully, following your persona and business rules.',
      });
    } else {
      parts.push({
        text: 'The customer sent a voice note. Listen to it, understand what they said, and reply naturally following your persona and business rules.',
      });
    }
    parts.push({ inlineData: { mimeType: media.mimetype, data: media.data } });
    return parts;
  } catch (err) {
    log('warn', `Failed to download media, falling back to text only: ${err.message}`);
    return userText || (isImage ? '[image]' : '[voice note]');
  }
}

async function getAiReply(chatId, geminiInput) {
  if (!geminiModel) {
    log('error', 'Gemini model not initialized (missing API key?) — sending fallback.');
    return FALLBACK_REPLY;
  }

  try {
    const chat = geminiModel.startChat({ history: toGeminiHistory(chatId) });
    const result = await chat.sendMessage(geminiInput);
    const text = result?.response?.text?.();

    if (!text || !text.trim()) {
      throw new Error('Empty response from Gemini');
    }
    return text.trim();
  } catch (err) {
    log('error', `Gemini reply failed: ${err.message}`);
    return FALLBACK_REPLY;
  }
}

// ============================================================
// Duplicate-message protection
// ============================================================

const processedMessageIds = new Set();

function isDuplicate(id) {
  if (!id) return false;
  if (processedMessageIds.has(id)) return true;
  processedMessageIds.add(id);
  setTimeout(() => processedMessageIds.delete(id), DEDUPE_TTL_MS);
  return false;
}

// ============================================================
// WhatsApp client
// ============================================================

let client = null;
let reconnectAttempts = 0;
let reconnectTimer = null;
let qrCount = 0;

function buildPuppeteerArgs() {
  const args = [
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--disable-dev-shm-usage',
    '--disable-accelerated-2d-canvas',
    '--disable-gpu',
    '--no-first-run',
    '--no-zygote',
    '--disable-background-networking',
    '--disable-breakpad',
    '--disable-component-update',
    '--disable-default-apps',
    '--disable-extensions',
    '--disable-sync',
    '--disable-translate',
    '--metrics-recording-only',
    '--mute-audio',
  ];
  // Single-process trades a little stability for a much smaller memory
  // footprint — worth it on Render's free 512MB plan. Set
  // PUPPETEER_SINGLE_PROCESS=false if you upgrade plans and see crashes.
  if (SINGLE_PROCESS) args.push('--single-process');
  return args;
}

function createClient() {
  const puppeteerConfig = {
    headless: true,
    args: buildPuppeteerArgs(),
  };
  if (process.env.PUPPETEER_EXECUTABLE_PATH) {
    puppeteerConfig.executablePath = process.env.PUPPETEER_EXECUTABLE_PATH;
  }

  const c = new Client({
    authStrategy: new LocalAuth({ dataPath: './.wwebjs_auth' }),
    puppeteer: puppeteerConfig,
  });

  c.on('qr', (qr) => {
    qrCount += 1;
    log('info', `QR code #${qrCount} received. Scan it with WhatsApp > Linked Devices.`);
    qrcodeTerminal.generate(qr, { small: true });
    if (qrCount > 1) {
      log('warn', 'A new QR code was generated — the previous one expired without being scanned.');
    }
  });

  c.on('authenticated', () => {
    log('info', 'WhatsApp authenticated successfully.');
  });

  c.on('auth_failure', (msg) => {
    log('error', `WhatsApp authentication failure: ${msg}`);
  });

  c.on('ready', () => {
    reconnectAttempts = 0;
    qrCount = 0;
    log('info', 'Lucky AI Assistant is connected and ready.');
  });

  c.on('disconnected', (reason) => {
    log('warn', `WhatsApp disconnected: ${reason}`);
    scheduleReconnect();
  });

  c.on('message', async (message) => {
    try {
      await handleIncomingMessage(message);
    } catch (err) {
      log('error', `Unhandled error in message handler: ${err.message}`);
    }
  });

  return c;
}

function scheduleReconnect() {
  if (reconnectTimer) return; // already scheduled
  reconnectAttempts += 1;

  const delay = Math.min(RECONNECT_BASE_DELAY_MS * 2 ** (reconnectAttempts - 1), RECONNECT_MAX_DELAY_MS);
  log('info', `Reconnecting in ${Math.round(delay / 1000)}s (attempt #${reconnectAttempts})...`);

  reconnectTimer = setTimeout(async () => {
    reconnectTimer = null;

    if (client) {
      try {
        await client.destroy();
      } catch (err) {
        log('warn', `Error destroying old client before reconnect: ${err.message}`);
      }
    }

    try {
      client = createClient();
      await client.initialize();
    } catch (err) {
      log('error', `Reconnect attempt failed: ${err.message}`);
      scheduleReconnect();
    }
  }, delay);
}

async function handleIncomingMessage(message) {
  // Ignore group messages — reply only to private chats.
  if (message.from.endsWith('@g.us')) return;

  // Ignore status updates and any broadcast lists.
  if (message.from === 'status@broadcast' || message.from.endsWith('@broadcast') || message.isStatus) return;

  // Ignore anything sent by the bot itself (prevents reply loops).
  if (message.fromMe) return;

  // Only handle real private chats.
  if (!message.from.endsWith('@c.us')) return;

  const chatId = message.from;
  const userText = (message.body || '').trim();

  const isImage = message.hasMedia && message.type === 'image';
  const isVoice = message.hasMedia && (message.type === 'ptt' || message.type === 'audio');
  const isOtherMedia = message.hasMedia && !isImage && !isVoice;

  // Unsupported media (video/document/sticker/etc.) with no caption text —
  // reply briefly instead of burning a Gemini call on nothing useful.
  if (isOtherMedia && !userText) {
    try {
      await message.reply('Yeh file mujhe samajh nahi aa rahi 🙏 Please apna sawal likh kar bata dein.');
    } catch (err) {
      log('warn', `Failed to send unsupported-media reply: ${err.message}`);
    }
    return;
  }
  if (isOtherMedia && userText) {
    // Treat the caption as a normal text question.
  } else if (!isImage && !isVoice && !userText) {
    return; // nothing to respond to
  }

  const messageId = message.id && message.id._serialized;
  if (isDuplicate(messageId)) return;

  log('info', `Message from ${chatId}: ${userText || (isImage ? '[image]' : isVoice ? '[voice note]' : '[media]')}`);

  // Show "seen" + typing while Gemini thinks — runs concurrently so it
  // doesn't add latency to the reply.
  const chatPromise = message.getChat().catch((err) => {
    log('warn', `Could not load chat for indicators: ${err.message}`);
    return null;
  });

  const geminiInputPromise = buildGeminiInput(message, userText);

  const [chat, geminiInput] = await Promise.all([chatPromise, geminiInputPromise]);

  if (chat) {
    chat.sendSeen().catch((err) => log('warn', `sendSeen not supported/failed: ${err.message}`));
    chat.sendStateTyping().catch((err) => log('warn', `sendStateTyping not supported/failed: ${err.message}`));
  }

  const reply = await getAiReply(chatId, geminiInput);

  const historyUserEntry = userText || (isImage ? '[image]' : '[voice note]');
  pushToHistory(chatId, 'user', historyUserEntry);
  pushToHistory(chatId, 'model', reply);

  try {
    await message.reply(reply);
    log('info', `Replied to ${chatId}: ${reply.slice(0, 120)}`);
  } catch (err) {
    log('error', `Failed to send reply: ${err.message}`);
  } finally {
    if (chat) {
      chat.clearState().catch(() => {});
    }
  }
}

// ============================================================
// Boot
// ============================================================

function start() {
  log('info', '=================================================');
  log('info', ' Lucky AI Assistant — WhatsApp Bot');
  log('info', ` Business: ${BUSINESS_NAME} | Owner: ${OWNER_NAME}`);
  log('info', '=================================================');

  initGemini();

  client = createClient();
  client.initialize().catch((err) => {
    log('error', `WhatsApp initialization failed: ${err.message}`);
    scheduleReconnect();
  });
}

process.on('unhandledRejection', (reason) => {
  log('error', `Unhandled promise rejection: ${reason instanceof Error ? reason.message : reason}`);
});

process.on('uncaughtException', (err) => {
  log('error', `Uncaught exception: ${err.message}`);
});

start();
