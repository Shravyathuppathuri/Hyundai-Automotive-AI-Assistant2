import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { db, UPLOAD_ROOT, type DocumentChunkRow, type DocumentRow } from './db.ts';
import {
  embedQuery,
  embedTexts,
  extractPdfPagesWithGemini,
  type RetrievedChunkContext,
} from './gemini.ts';

const require = createRequire(import.meta.url);
const pdfParse = require('pdf-parse/lib/pdf-parse.js') as (
  dataBuffer: Buffer,
  options?: {
    pagerender?: (pageData: {
      getTextContent: () => Promise<{ items: Array<{ str: string; hasEOL?: boolean }> }>;
    }) => Promise<string>;
  }
) => Promise<{ numpages: number; text: string }>;

export interface ParsedPage {
  pageNumber: number;
  text: string;
}

export function computeFileHash(filePath: string): string {
  const hash = crypto.createHash('sha256');
  hash.update(fs.readFileSync(filePath));
  return hash.digest('hex');
}

export function resolveSafeUploadPath(filename: string): string {
  const resolved = path.resolve(UPLOAD_ROOT, filename);
  if (!resolved.startsWith(UPLOAD_ROOT + path.sep)) {
    throw new Error('Invalid file path outside upload directory');
  }
  return resolved;
}

async function extractPdfPages(filePath: string): Promise<{ numPages: number; pages: ParsedPage[] }> {
  const buffer = fs.readFileSync(filePath);
  const pages: ParsedPage[] = [];
  let pageCounter = 0;

  try {
    const data = await pdfParse(buffer, {
      pagerender: async (pageData) => {
        pageCounter += 1;
        const currentPage = pageCounter;
        const textContent = await pageData.getTextContent();
        let lastY: number | null = null;
        let pageText = '';
        for (const item of textContent.items as Array<{ str: string; transform?: number[]; hasEOL?: boolean }>) {
          const y = Array.isArray(item.transform) ? item.transform[5] : null;
          if (lastY !== null && y !== null && Math.abs(y - lastY) > 4) {
            pageText += '\n';
          }
          pageText += item.str;
          pageText += item.hasEOL ? '\n' : ' ';
          if (y !== null) lastY = y;
        }
        const cleaned = pageText
          .replace(/[ \t]+/g, ' ')
          .replace(/\n{3,}/g, '\n\n')
          .trim();
        pages.push({ pageNumber: currentPage, text: cleaned });
        return cleaned;
      },
    });

    if (pages.length === 0 && data.text?.trim()) {
      pages.push({ pageNumber: 1, text: data.text.trim() });
    }

    const totalChars = pages.reduce((sum, p) => sum + p.text.trim().length, 0);
    if (totalChars >= 20) {
      return { numPages: data.numpages || pages.length, pages };
    }
  } catch (err) {
    console.warn(
      'Local pdf-parse failed, attempting Gemini PDF extraction fallback:',
      err instanceof Error ? err.message : String(err)
    );
  }

  // Fallback for modern compressed XRef PDFs or scanned image-based brochures
  const geminiPages = await extractPdfPagesWithGemini(buffer);
  return {
    numPages: geminiPages.length,
    pages: geminiPages,
  };
}

function detectSectionTitle(text: string): string | null {
  const lines = text
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);
  for (const line of lines.slice(0, 3)) {
    if (line.length >= 4 && line.length <= 72 && !line.endsWith('.')) {
      return line;
    }
  }
  return null;
}

function chunkPages(pages: ParsedPage[], targetChars = 900, overlapChars = 160) {
  const chunks: Array<{
    pageNumber: number;
    chunkIndex: number;
    sectionTitle: string | null;
    content: string;
  }> = [];
  let globalIndex = 0;

  for (const page of pages) {
    const raw = page.text.trim();
    if (!raw) continue;

    if (raw.length <= targetChars) {
      chunks.push({
        pageNumber: page.pageNumber,
        chunkIndex: globalIndex++,
        sectionTitle: detectSectionTitle(raw),
        content: raw,
      });
      continue;
    }

    const paragraphs = raw.split(/\n{2,}/);
    let current = '';

    for (const para of paragraphs) {
      const candidate = current ? `${current}\n\n${para}` : para;
      if (candidate.length <= targetChars) {
        current = candidate;
      } else {
        if (current) {
          chunks.push({
            pageNumber: page.pageNumber,
            chunkIndex: globalIndex++,
            sectionTitle: detectSectionTitle(current),
            content: current.trim(),
          });
          const tail = current.slice(Math.max(0, current.length - overlapChars));
          current = `${tail}\n\n${para}`.trim();
        } else {
          let start = 0;
          while (start < para.length) {
            const slice = para.slice(start, start + targetChars).trim();
            if (slice) {
              chunks.push({
                pageNumber: page.pageNumber,
                chunkIndex: globalIndex++,
                sectionTitle: detectSectionTitle(slice),
                content: slice,
              });
            }
            if (start + targetChars >= para.length) break;
            start += targetChars - overlapChars;
          }
          current = '';
        }
      }
    }

    if (current.trim()) {
      chunks.push({
        pageNumber: page.pageNumber,
        chunkIndex: globalIndex++,
        sectionTitle: detectSectionTitle(current),
        content: current.trim(),
      });
    }
  }

  return chunks;
}

function normalizeL2(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  return norm > 0 ? vec.map((v) => v / norm) : vec;
}

function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export async function ingestPdfDocument(documentId: number): Promise<void> {
  const doc = db.prepare('SELECT * FROM documents WHERE id = ?').get(documentId) as DocumentRow | undefined;
  if (!doc) {
    throw new Error(`Document ${documentId} not found`);
  }

  try {
    db.prepare('UPDATE documents SET processing_status = ?, error_message = NULL WHERE id = ?').run(
      'processing',
      documentId
    );

    const filePath = resolveSafeUploadPath(doc.filename);
    if (!fs.existsSync(filePath)) {
      throw new Error('Brochure PDF file could not be located on disk.');
    }

    const { numPages, pages } = await extractPdfPages(filePath);
    const totalChars = pages.reduce((acc, p) => acc + p.text.trim().length, 0);
    if (numPages === 0 || totalChars < 20) {
      throw new Error('This PDF contains no extractable text.');
    }

    const chunks = chunkPages(pages);
    if (chunks.length === 0) {
      throw new Error('No readable text chunks could be produced from this PDF brochure.');
    }

    const textsToEmbed = chunks.map(
      (c) => `Hyundai ${doc.vehicle_model} (${doc.original_name}, Page ${c.pageNumber}):\n${c.content}`
    );
    const embeddings = await embedTexts(textsToEmbed);
    const now = new Date().toISOString();

    const tx = db.transaction(() => {
      db.prepare('DELETE FROM document_chunks WHERE document_id = ?').run(documentId);
      const insertStmt = db.prepare(`
        INSERT INTO document_chunks (
          document_id, user_id, vehicle_model, page_number, chunk_index, section_title, content, embedding, embedding_model, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
      `);

      for (let i = 0; i < chunks.length; i++) {
        const chunk = chunks[i];
        const vec = embeddings[i] ? normalizeL2(embeddings[i]!) : null;
        insertStmt.run(
          documentId,
          doc.user_id,
          doc.vehicle_model,
          chunk.pageNumber,
          chunk.chunkIndex,
          chunk.sectionTitle,
          chunk.content,
          vec ? JSON.stringify(vec) : null,
          vec ? 'gemini-embedding-2' : null,
          now
        );
      }

      db.prepare(
        'UPDATE documents SET page_count = ?, chunk_count = ?, processing_status = ?, error_message = NULL WHERE id = ?'
      ).run(numPages, chunks.length, 'indexed', documentId);
    });

    tx();
  } catch (err) {
    const message = err instanceof Error ? err.message : 'PDF processing failed (corrupted or unreadable PDF).';
    db.prepare('UPDATE documents SET processing_status = ?, error_message = ? WHERE id = ?').run(
      'failed',
      message,
      documentId
    );
    throw err;
  }
}

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'and', 'or', 'of', 'to', 'in', 'for', 'on', 'with', 'between',
  'what', 'which', 'is', 'are', 'how', 'does', 'do', 'can', 'me', 'my', 'i', 'vs',
  'versus', 'compare', 'comparison', 'recommend', 'recommendation', 'about', 'tell',
  'hyundai', 'car', 'vehicle', 'model', 'models', 'brochure', 'features', 'specs',
  'specifications', 'list', 'please', 'should', 'buy', 'best', 'good', 'need',
]);

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9().-]+/g, ' ')
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));
}

function modelMatchesQuery(vehicleModel: string, rawQueryLower: string): boolean {
  const cleanedModel = vehicleModel
    .toLowerCase()
    .replace(/\bhyundai\b/g, '')
    .trim();
  if (!cleanedModel) return false;
  if (rawQueryLower.includes(cleanedModel)) return true;
  const modelTokens = cleanedModel.split(/\s+/).filter((t) => t.length >= 2);
  return modelTokens.some((token) => rawQueryLower.includes(token));
}

function computeLexicalScore(
  queryTokens: string[],
  rawQueryLower: string,
  chunkText: string,
  modelName: string
): number {
  if (queryTokens.length === 0) return 0;
  const contentLower = chunkText.toLowerCase();
  const modelLower = modelName.toLowerCase();
  let score = 0;

  for (const token of queryTokens) {
    if (modelLower.includes(token)) score += 1.8;
    const occurrences = contentLower.split(token).length - 1;
    if (occurrences > 0) score += 1 + Math.min(occurrences - 1, 4) * 0.35;
  }

  const bonusTerms = [
    'variant', 'executive', 'prestige', 'platinum', 'signature', 'sx(o)',
    'asta', 'sportz', 'adas', 'engine', 'safety', 'boot', 'dimensions', 'cng',
    'diesel', 'turbo', 'transmission', 'sunroof', 'ventilated',
  ];
  for (const term of bonusTerms) {
    if (rawQueryLower.includes(term) && contentLower.includes(term)) {
      score += 1.25;
    }
  }

  return score / Math.max(queryTokens.length, 1);
}

export async function retrieveRelevantChunks(params: {
  userId: number;
  query: string;
  documentIds?: number[];
  vehicleModels?: string[];
  topK?: number;
}): Promise<{
  chunks: RetrievedChunkContext[];
  availableModels: string[];
}> {
  const topK = params.topK ?? 14;

  const docs = db
    .prepare("SELECT * FROM documents WHERE user_id = ? AND processing_status = 'indexed' ORDER BY id ASC")
    .all(params.userId) as DocumentRow[];

  const availableModels = Array.from(new Set(docs.map((d) => d.vehicle_model)));
  if (docs.length === 0) return { chunks: [], availableModels: [] };

  let targetDocs = docs;
  if (params.documentIds && params.documentIds.length > 0) {
    targetDocs = targetDocs.filter((d) => params.documentIds!.includes(d.id));
  }
  if (params.vehicleModels && params.vehicleModels.length > 0) {
    const modelSet = new Set(params.vehicleModels.map((m) => m.toLowerCase()));
    targetDocs = targetDocs.filter((d) => modelSet.has(d.vehicle_model.toLowerCase()));
  }

  if (targetDocs.length === 0) return { chunks: [], availableModels };

  const docMap = new Map<number, DocumentRow>(targetDocs.map((d) => [d.id, d]));
  const placeholders = targetDocs.map(() => '?').join(',');
  const chunkRows = db
    .prepare(`SELECT * FROM document_chunks WHERE document_id IN (${placeholders})`)
    .all(...targetDocs.map((d) => d.id)) as DocumentChunkRow[];

  if (chunkRows.length === 0) return { chunks: [], availableModels };

  const rawQueryLower = params.query.toLowerCase();
  const queryTokens = tokenize(params.query);
  const rawQueryVec = await embedQuery(params.query);
  const queryVec = rawQueryVec ? normalizeL2(rawQueryVec) : null;

  const mentionedModels = availableModels.filter((m) => modelMatchesQuery(m, rawQueryLower));

  const scored: RetrievedChunkContext[] = chunkRows.map((row) => {
    const doc = docMap.get(row.document_id)!;
    const lexical = computeLexicalScore(queryTokens, rawQueryLower, row.content, row.vehicle_model);
    let semantic = 0;

    if (queryVec && row.embedding) {
      try {
        const chunkVec = JSON.parse(row.embedding) as number[];
        semantic = Math.max(0, cosineSimilarity(queryVec, chunkVec));
      } catch {
        semantic = 0;
      }
    }

    const modelBoost = mentionedModels.includes(row.vehicle_model) ? 0.35 : 0;
    const combinedScore =
      queryVec && row.embedding
        ? semantic * 0.68 + Math.min(lexical / 3, 1) * 0.32 + modelBoost
        : lexical + modelBoost;

    return {
      chunkId: row.id,
      documentId: row.document_id,
      documentName: doc.original_name,
      vehicleModel: row.vehicle_model,
      pageNumber: row.page_number,
      sectionTitle: row.section_title,
      content: row.content,
      score: Number(combinedScore.toFixed(4)),
    };
  });

  scored.sort((a, b) => b.score - a.score);

  if (mentionedModels.length >= 2) {
    const perModelQuota = Math.max(4, Math.floor(topK / mentionedModels.length));
    const selected: RetrievedChunkContext[] = [];
    const seen = new Set<number>();

    for (const model of mentionedModels) {
      for (const c of scored.filter((item) => item.vehicleModel === model).slice(0, perModelQuota)) {
        if (!seen.has(c.chunkId)) {
          seen.add(c.chunkId);
          selected.push(c);
        }
      }
    }
    for (const c of scored) {
      if (selected.length >= topK) break;
      if (!seen.has(c.chunkId)) {
        seen.add(c.chunkId);
        selected.push(c);
      }
    }
    return { chunks: selected, availableModels };
  }

  if (mentionedModels.length === 0 && targetDocs.length > 1) {
    const selected: RetrievedChunkContext[] = [];
    const seen = new Set<number>();
    const minPerDoc = Math.max(2, Math.floor(topK / targetDocs.length));

    for (const doc of targetDocs) {
      for (const c of scored.filter((item) => item.documentId === doc.id).slice(0, minPerDoc)) {
        if (!seen.has(c.chunkId)) {
          seen.add(c.chunkId);
          selected.push(c);
        }
      }
    }
    for (const c of scored) {
      if (selected.length >= topK) break;
      if (!seen.has(c.chunkId)) {
        seen.add(c.chunkId);
        selected.push(c);
      }
    }
    return { chunks: selected, availableModels };
  }

  return { chunks: scored.slice(0, topK), availableModels };
}
