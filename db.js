// db.js — everything about the vector database (Qdrant) lives here.
//
// WHAT IS A VECTOR DB?
//   A normal DB finds rows by exact match ("WHERE name = 'x'").
//   A vector DB stores lists of numbers (embeddings) and finds the ones
//   *closest in meaning* to a query embedding. That is the "R" (retrieval) in RAG.
//
// WHY QDRANT?
//   Open source, runs in one Docker container, fast, has a nice dashboard
//   (http://localhost:6333/dashboard). Start it with:  docker compose up -d
//   Production options: Qdrant Cloud (same code, just a URL + API key — this is
//   what we use on Render), pgvector (if you already use Postgres), Pinecone.
//
// LIBRARIES USED
//   @langchain/qdrant       -> LangChain wrapper: handles "embed + store" and
//                              "embed + search" for us in one call.
//   @langchain/openai       -> the embedding model (text -> numbers).
//   @qdrant/js-client-rest  -> the official Qdrant client, used directly for
//                              admin things: list / delete documents, indexes.

import 'dotenv/config';
import { QdrantClient } from '@qdrant/js-client-rest';
import { QdrantVectorStore } from '@langchain/qdrant';
import { OpenAIEmbeddings } from '@langchain/openai';

export const QDRANT_URL = process.env.QDRANT_URL || 'http://localhost:6333';

// A "collection" in Qdrant is like a table. All chunks of our documents go here.
export const COLLECTION_NAME = process.env.QDRANT_COLLECTION || 'documents';

// LangChain stores each chunk in Qdrant as { content: "...", metadata: {...} }.
// We put the file name in metadata.source, so this is the field we filter on.
const SOURCE_FIELD = 'metadata.source';

// IMPORTANT: indexing and querying MUST use the same embedding model.
// Different models produce vectors in different "spaces" (and even different
// sizes: text-embedding-3-small = 1536 numbers), so mixing them returns garbage.
// That is why the model is defined once, here, and imported everywhere.
export function getEmbeddings() {
  return new OpenAIEmbeddings({
    model: process.env.OPENAI_EMBEDDING_MODEL || 'text-embedding-3-small',
  });
}

// Raw Qdrant client. Locally there is no API key; Qdrant Cloud needs one.
// checkCompatibility: false just silences a version-check warning.
export const qdrantClient = new QdrantClient({
  url: QDRANT_URL,
  apiKey: process.env.QDRANT_API_KEY || undefined,
  checkCompatibility: false,
});

// Fail early with a helpful message instead of a confusing network error.
export async function checkQdrantIsRunning() {
  try {
    await qdrantClient.getCollections();
  } catch {
    throw new Error(
      `Can't reach Qdrant at ${QDRANT_URL}. Locally: start Docker, then run "docker compose up -d". ` +
        'On Render: check QDRANT_URL and QDRANT_API_KEY.'
    );
  }
}

export function checkOpenAIKey() {
  if (!process.env.OPENAI_API_KEY) {
    throw new Error('OPENAI_API_KEY is missing. Run: cp .env.example .env  and add your key.');
  }
}

async function collectionExists() {
  const { exists } = await qdrantClient.collectionExists(COLLECTION_NAME);
  return exists;
}

// A "payload index" lets Qdrant filter by a field quickly (like a SQL index).
// We filter by file name when deleting / replacing a document.
// Qdrant Cloud can refuse filters on un-indexed fields, so we always create it.
async function ensureSourceIndex() {
  await qdrantClient.createPayloadIndex(COLLECTION_NAME, {
    field_name: SOURCE_FIELD,
    field_schema: 'keyword',
    wait: true,
  });
}

// Used when indexing: embed every chunk and store it in Qdrant.
// fromDocuments creates the collection automatically if it doesn't exist.
export async function addDocuments(docs) {
  await QdrantVectorStore.fromDocuments(docs, getEmbeddings(), {
    client: qdrantClient,
    collectionName: COLLECTION_NAME,
  });
  await ensureSourceIndex();
}

// Used when answering: connect to the collection that indexing already filled.
export async function getVectorStore() {
  if (!(await collectionExists())) {
    throw new Error('No documents indexed yet. Upload a document first.');
  }
  return QdrantVectorStore.fromExistingCollection(getEmbeddings(), {
    client: qdrantClient,
    collectionName: COLLECTION_NAME,
  });
}

// List indexed documents with their chunk counts, e.g. [{ source: "1.pdf", chunks: 42 }].
// "scroll" walks through all points page by page. We only ask for the file
// name (not the vectors or text) to keep it cheap.
export async function listDocuments() {
  if (!(await collectionExists())) return [];

  const counts = new Map();
  let offset;
  do {
    const page = await qdrantClient.scroll(COLLECTION_NAME, {
      limit: 1000,
      offset,
      with_payload: { include: [SOURCE_FIELD] },
      with_vector: false,
    });
    for (const point of page.points) {
      const source = point.payload?.metadata?.source ?? 'unknown';
      counts.set(source, (counts.get(source) ?? 0) + 1);
    }
    offset = page.next_page_offset ?? undefined;
  } while (offset !== undefined);

  return [...counts].map(([source, chunks]) => ({ source, chunks }));
}

// Delete every chunk of one document. Also used before re-indexing a file
// with the same name, so uploading it twice doesn't create duplicates.
export async function deleteDocument(source) {
  if (!(await collectionExists())) return;
  await ensureSourceIndex();
  await qdrantClient.delete(COLLECTION_NAME, {
    wait: true,
    filter: { must: [{ key: SOURCE_FIELD, match: { value: source } }] },
  });
}
