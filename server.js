// server.js — the web version: an HTTP API + the chat UI in /public.
//
// Run locally:  npm start   ->  http://localhost:3000
//
// LIBRARIES USED
//   express             -> the most common Node web framework. Routes like
//                          "POST /api/chat" map to a function. (Alternatives:
//                          Fastify is faster, Next.js if you want React + API in one.)
//   multer              -> handles file uploads (multipart/form-data). We keep the
//                          file in memory (not on disk) because Render's disk is
//                          wiped on every restart anyway.
//   express-rate-limit  -> stops one person from spamming requests. Every request
//                          to /api/chat costs YOU money (OpenAI), so on a public
//                          URL this is a must.
//
// SECURITY (important once it's on the internet)
//   - The OpenAI key stays on the server. The browser never sees it.
//   - Set APP_PASSWORD so random visitors can't upload, delete, or burn your credits.
//   - Inputs are size-limited (file size, question length, history length).

import 'dotenv/config';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import express from 'express';
import multer from 'multer';
import rateLimit from 'express-rate-limit';
import { indexDocument, streamAnswer, SUPPORTED_EXTENSIONS } from './rag.js';
import { checkOpenAIKey, checkQdrantIsRunning, listDocuments, deleteDocument } from './db.js';

const PORT = process.env.PORT || 3000; // Render sets PORT for us
const APP_PASSWORD = process.env.APP_PASSWORD || '';
const MAX_FILE_MB = 10;
const MAX_QUESTION_CHARS = 2000;

const app = express();
const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Render (like most hosts) sits behind a proxy. This makes req.ip the real
// visitor's IP, so rate limiting counts per person, not per proxy.
app.set('trust proxy', 1);
app.use(express.json({ limit: '200kb' }));
app.use(express.static(path.join(__dirname, 'public')));

// ---------- Health check ----------
// Render pings this to know the app started. No password needed.
app.get('/api/health', (req, res) => res.json({ ok: true }));

// Tells the UI whether to show the password screen.
app.get('/api/config', (req, res) => {
  res.json({ passwordRequired: Boolean(APP_PASSWORD), maxFileMb: MAX_FILE_MB, extensions: SUPPORTED_EXTENSIONS });
});

// ---------- Password check ----------
// The UI sends the password in the "x-app-password" header on every request.
// timingSafeEqual compares in constant time, so attackers can't guess the
// password letter by letter by measuring response times.
function requirePassword(req, res, next) {
  if (!APP_PASSWORD) return next();
  const given = Buffer.from(req.get('x-app-password') || '');
  const expected = Buffer.from(APP_PASSWORD);
  if (given.length === expected.length && crypto.timingSafeEqual(given, expected)) return next();
  res.status(401).json({ error: 'Wrong or missing password.' });
}
app.use('/api', requirePassword);

// ---------- Rate limits ----------
const chatLimiter = rateLimit({ windowMs: 60_000, limit: 20, message: { error: 'Too many questions. Wait a minute and try again.' } });
const uploadLimiter = rateLimit({ windowMs: 60 * 60_000, limit: 20, message: { error: 'Upload limit reached. Try again in an hour.' } });

// ---------- Documents ----------
app.get('/api/documents', async (req, res, next) => {
  try {
    res.json({ documents: await listDocuments() });
  } catch (err) {
    next(err);
  }
});

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_FILE_MB * 1024 * 1024, files: 1 },
});

app.post('/api/documents', uploadLimiter, upload.single('file'), async (req, res, next) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No file received.' });
    // Browsers send file names as latin1; convert so names like "नोट्स.pdf" survive.
    const fileName = path.basename(Buffer.from(req.file.originalname, 'latin1').toString('utf8'));
    const ext = path.extname(fileName).toLowerCase();
    if (!SUPPORTED_EXTENSIONS.includes(ext)) {
      return res.status(400).json({ error: `Only ${SUPPORTED_EXTENSIONS.join(', ')} files are supported.` });
    }
    res.json(await indexDocument(req.file.buffer, fileName));
  } catch (err) {
    next(err);
  }
});

app.delete('/api/documents/:source', async (req, res, next) => {
  try {
    await deleteDocument(req.params.source);
    res.json({ ok: true });
  } catch (err) {
    next(err);
  }
});

// ---------- Chat (streamed) ----------
// Streaming = the answer appears word by word instead of after 5–10 seconds of
// nothing. We send "NDJSON": one JSON object per line, e.g.
//   {"type":"sources","sources":[...]}
//   {"type":"token","text":"RAG "}
//   {"type":"token","text":"means..."}
//   {"type":"done"}
// (Server-Sent Events is the other common choice; NDJSON works with a plain POST.)
app.post('/api/chat', chatLimiter, async (req, res) => {
  const question = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
  if (!question) return res.status(400).json({ error: 'Please type a question.' });
  if (question.length > MAX_QUESTION_CHARS) {
    return res.status(400).json({ error: `Questions can be at most ${MAX_QUESTION_CHARS} characters.` });
  }

  // Only accept well-formed history from the browser; never trust it blindly.
  const history = (Array.isArray(req.body.history) ? req.body.history : [])
    .filter((m) => ['user', 'assistant'].includes(m?.role) && typeof m.content === 'string')
    .slice(-20)
    .map((m) => ({ role: m.role, content: m.content.slice(0, 8000) }));

  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('X-Accel-Buffering', 'no'); // tell proxies not to hold the stream back

  // If the user presses "Stop" or closes the tab, stop generating (and paying).
  let clientGone = false;
  res.on('close', () => {
    clientGone = true;
  });

  const send = (obj) => res.write(JSON.stringify(obj) + '\n');
  try {
    for await (const event of streamAnswer(question, history)) {
      if (clientGone) break;
      if (event.type === 'sources') {
        // Send short previews only; the browser doesn't need whole chunks.
        send({ type: 'sources', sources: event.sources.map((s) => ({ ...s, text: s.text.slice(0, 300) })) });
      } else {
        send(event);
      }
    }
    send({ type: 'done' });
  } catch (err) {
    console.error(err);
    send({ type: 'error', error: friendlyError(err) });
  }
  res.end();
});

// ---------- Errors ----------
// Turn library errors into messages a user can act on.
function friendlyError(err) {
  if (err?.code === 'LIMIT_FILE_SIZE') return `File is too large. The limit is ${MAX_FILE_MB} MB.`;
  if (err?.status === 401 || /api key/i.test(err?.message ?? '')) return 'The server\'s OpenAI key is invalid. Check OPENAI_API_KEY.';
  if (err?.status === 429) return 'OpenAI rate limit or quota reached. Try again shortly, or check your OpenAI billing.';
  return err?.message || 'Something went wrong. Please try again.';
}

app.use((err, req, res, next) => {
  console.error(err);
  res.status(err?.code === 'LIMIT_FILE_SIZE' ? 413 : 500).json({ error: friendlyError(err) });
});

// ---------- Start ----------
try {
  checkOpenAIKey();
  await checkQdrantIsRunning();
} catch (err) {
  console.error('❌', err.message);
  process.exit(1);
}
if (!APP_PASSWORD) {
  console.warn('⚠️  APP_PASSWORD is not set: anyone who can open this site can use it. Fine locally, not on Render.');
}
app.listen(PORT, () => console.log(`✅ DocChat running at http://localhost:${PORT}`));
