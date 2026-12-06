import { GoogleGenAI, ThinkingLevel, type GenerateContentParameters, type GenerateContentResponse } from '@google/genai';

const TEXT_LLM_MODELS = ['gemini-3.1-flash-lite', 'gemini-4-hydrogen'] as const;
type TextLlmModel = (typeof TEXT_LLM_MODELS)[number];

const modelCooldownUntil = new Map<TextLlmModel, number>();

export class GeminiServiceError extends Error {
  statusCode: number;
  constructor(statusCode: number, message: string) {
    super(message);
    this.name = 'GeminiServiceError';
    this.statusCode = statusCode;
  }
}

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new GeminiServiceError(
      500,
      'GEMINI_API_KEY is not configured. Please select or add your key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function isQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED') || msg.includes('quota');
}

function isTransientError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return (
    msg.includes('503') ||
    msg.includes('UNAVAILABLE') ||
    msg.includes('high demand') ||
    msg.includes('500') ||
    msg.includes('ECONNRESET') ||
    msg.includes('fetch failed')
  );
}

function formatFriendlyGeminiError(err: unknown): GeminiServiceError {
  if (err instanceof GeminiServiceError) return err;
  const msg = err instanceof Error ? err.message : String(err);

  if (isQuotaError(err)) {
    return new GeminiServiceError(
      429,
      'Daily free-tier Gemini API quota has been reached. You can select a billing-enabled API key in Settings > Secrets for higher limits, or try again later.'
    );
  }
  if (msg.includes('PERMISSION_DENIED') || msg.includes('API_KEY_INVALID') || msg.includes('403')) {
    return new GeminiServiceError(
      403,
      'The configured Gemini API key was rejected. Please verify your key in Settings > Secrets.'
    );
  }
  if (isTransientError(err)) {
    return new GeminiServiceError(
      503,
      'The Gemini AI service is temporarily experiencing high demand. Please retry in a few moments.'
    );
  }
  return new GeminiServiceError(500, 'Failed to generate AI response. Please try again.');
}

async function withGeminiRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      if (!isTransientError(err) || attempt === maxRetries) {
        break;
      }
      const delayMs = 700 * Math.pow(2, attempt);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

async function generateWithLlmFallback(
  buildParams: (model: TextLlmModel) => GenerateContentParameters
): Promise<GenerateContentResponse> {
  const ai = getAiClient();
  const now = Date.now();

  const readyModels = TEXT_LLM_MODELS.filter((m) => (modelCooldownUntil.get(m) ?? 0) <= now);
  const candidates: TextLlmModel[] =
    readyModels.length > 0 ? readyModels : [...TEXT_LLM_MODELS];

  let lastError: unknown;
  for (const model of candidates) {
    try {
      const response = await withGeminiRetry(() => ai.models.generateContent(buildParams(model)));
      modelCooldownUntil.delete(model);
      return response;
    } catch (err) {
      lastError = err;
      if (isQuotaError(err)) {
        modelCooldownUntil.set(model, Date.now() + 10 * 60 * 1000);
        console.warn(`Gemini model ${model} hit quota limit (429); trying fallback LLM model.`);
        continue;
      }
      if (isTransientError(err)) {
        console.warn(`Gemini model ${model} unavailable after retries; trying fallback LLM model.`);
        continue;
      }
      throw formatFriendlyGeminiError(err);
    }
  }

  throw formatFriendlyGeminiError(lastError);
}

/**
 * Generates one embedding vector per text string using gemini-embedding-2.
 */
export async function embedTexts(texts: string[]): Promise<(number[] | null)[]> {
  if (texts.length === 0) return [];
  try {
    const ai = getAiClient();
    const results: (number[] | null)[] = new Array(texts.length).fill(null);
    const concurrency = 5;

    for (let i = 0; i < texts.length; i += concurrency) {
      const slice = texts.slice(i, i + concurrency);
      const batchVectors = await Promise.all(
        slice.map(async (text) => {
          try {
            const response = await ai.models.embedContent({
              model: 'gemini-embedding-2',
              contents: text,
            });
            const vec = response.embeddings?.[0]?.values;
            return Array.isArray(vec) && vec.length > 0 ? vec : null;
          } catch {
            return null;
          }
        })
      );
      for (let j = 0; j < batchVectors.length; j++) {
        results[i + j] = batchVectors[j];
      }
    }
    return results;
  } catch (err) {
    console.warn(
      'Embedding generation skipped (falling back to lexical retrieval):',
      err instanceof Error ? err.message : String(err)
    );
    return texts.map(() => null);
  }
}

export async function embedQuery(query: string): Promise<number[] | null> {
  const [vec] = await embedTexts([query]);
  return vec ?? null;
}

/**
 * Fallback PDF text extraction using Gemini multimodal PDF understanding
 * for scanned image PDFs or modern PDFs that pdf-parse cannot decode.
 */
export async function extractPdfPagesWithGemini(
  pdfBuffer: Buffer
): Promise<Array<{ pageNumber: number; text: string }>> {
  const base64Pdf = pdfBuffer.toString('base64');

  const response = await generateWithLlmFallback((model) => ({
    model,
    contents: {
      parts: [
        {
          inlineData: {
            mimeType: 'application/pdf',
            data: base64Pdf,
          },
        },
        {
          text: 'Extract all readable text, specifications, feature lists, variant tables, engines, dimensions, and safety details from every page of this Hyundai brochure PDF. Separate each page with an exact marker line: === PAGE N === (for example === PAGE 1 ===, === PAGE 2 ===). Preserve all numbers, units, and trim names verbatim without summarizing or omitting specs.',
        },
      ],
    },
    config: {
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
    },
  }));

  const rawText = response.text?.trim() || '';
  if (!rawText) return [];

  const pageMatches = rawText.split(/===\s*PAGE\s+(\d+)\s*===/i);
  if (pageMatches.length <= 1) {
    return [{ pageNumber: 1, text: rawText }];
  }

  const pages: Array<{ pageNumber: number; text: string }> = [];
  for (let i = 1; i < pageMatches.length; i += 2) {
    const pageNumber = Number(pageMatches[i]) || pages.length + 1;
    const text = (pageMatches[i + 1] || '').trim();
    if (text) {
      pages.push({ pageNumber, text });
    }
  }
  return pages;
}

export interface RetrievedChunkContext {
  chunkId: number;
  documentId: number;
  documentName: string;
  vehicleModel: string;
  pageNumber: number;
  sectionTitle: string | null;
  content: string;
  score: number;
}

export interface ChatTurnInput {
  role: 'user' | 'assistant';
  content: string;
}

const CONSULTANT_SYSTEM_INSTRUCTION = `You are an expert Hyundai Automotive Sales & Technical Consultant powered by retrieval-augmented generation over official Hyundai PDF brochures.

STRICT GROUNDING RULES:
1. Answer ONLY using facts, figures, trim names, powertrains, dimensions, safety equipment, comfort features, and technology specifications explicitly present in the <brochure_context> excerpts provided in this request.
2. NEVER invent, guess, extrapolate, or recall outside specifications, ex-showroom prices, mileage (km/l) figures, crash test star ratings, colors, or features that are not directly supported by the provided <brochure_context> excerpts.
3. If the user asks about a Hyundai vehicle model whose brochure is NOT in the uploaded brochures, or asks for any specific specification not found in the retrieved excerpts, clearly state:
   "I could not find sufficient information about this specification in the uploaded Hyundai brochures."
   Follow that sentence with a brief clarification of what is missing vs. what models are currently indexed.
4. MANDATORY CONSULTATION CAPABILITIES:
   - **Hyundai Alcazar Features**: Organize clearly into Engine & Powertrain Options, Safety & ADAS Systems, Interior & Comfort Features, Infotainment & Technology, and Variant Highlights, citing brochure pages.
   - **Alcazar vs Creta Comparison**: Always provide a structured Markdown comparison table covering Engine Specifications, Transmission, Performance (Power/Torque), Seating Capacity, Exterior Dimensions, Boot Space, Safety, Comfort, Infotainment, and Technology.
   - **Alcazar Variant Comparison**: Compare available Alcazar variants (Executive, Prestige, Platinum, Signature) across Engine & Transmission, Safety Features, Exterior Features, Interior Features, Comfort, Technology, and Additional Features in a clear Markdown matrix. Explicitly note any attribute not specified per trim in the brochure.
   - **i20 vs Aura Recommendation**: Evaluate both models strictly from the brochures (engine output/CNG availability, 311L vs 402L boot space, dimensions, safety, infotainment, sunroof, and key limitations), recommend the better-fitting model with reasons and limitations, and ask clarifying follow-up questions on: (1) Budget tier, (2) Number of passengers, (3) Primary usage, (4) Driving conditions, (5) Preferred fuel type, and (6) Comfort & safety priorities when not yet specified.
   - **Uploaded Custom Brochures**: When the user asks about any newly uploaded Hyundai model present in <brochure_context>, summarize and answer thoroughly from its extracted brochure chunks with page citations.
5. SOURCE CITATIONS:
   - Cite brochure sources inline as [Document Name, Page X].
   - End grounded answers with a "### Brochure Sources Referenced" section listing each cited brochure filename, model, and page numbers.`;

export async function generateConsultantResponse(params: {
  query: string;
  history: ChatTurnInput[];
  retrievedChunks: RetrievedChunkContext[];
  availableModels: string[];
}): Promise<string> {
  const contextBlock =
    params.retrievedChunks.length > 0
      ? params.retrievedChunks
          .map(
            (chunk, idx) =>
              `[Excerpt ${idx + 1} | Document: ${chunk.documentName} | Model: ${chunk.vehicleModel} | Page: ${chunk.pageNumber}${chunk.sectionTitle ? ` | Section: ${chunk.sectionTitle}` : ''}]\n${chunk.content}`
          )
          .join('\n\n---\n\n')
      : 'NO MATCHING BROCHURE EXCERPTS WERE FOUND FOR THIS QUERY.';

  const indexedModelsLine =
    params.availableModels.length > 0
      ? `Currently indexed Hyundai brochure models: ${params.availableModels.join(', ')}.`
      : 'No Hyundai brochures are currently indexed in this user workspace.';

  const historyLines = params.history
    .slice(-8)
    .map((msg) => `${msg.role === 'user' ? 'Customer' : 'Consultant'}: ${msg.content}`)
    .join('\n\n');

  const prompt = `${indexedModelsLine}

<brochure_context>
${contextBlock}
</brochure_context>

${historyLines ? `<recent_conversation>\n${historyLines}\n</recent_conversation>\n\n` : ''}Customer Question: ${params.query}

Provide a clear, structured, brochure-grounded consultation response following all grounding, comparison, recommendation, and citation rules. If the requested Hyundai model or specification is not present in <brochure_context>, begin verbatim with: "I could not find sufficient information about this specification in the uploaded Hyundai brochures."`;

  const response = await generateWithLlmFallback((model) => ({
    model,
    contents: prompt,
    config: {
      systemInstruction: CONSULTANT_SYSTEM_INSTRUCTION,
      thinkingConfig: {
        thinkingLevel: ThinkingLevel.LOW,
      },
    },
  }));

  const text = response.text?.trim();
  if (!text) {
    throw new GeminiServiceError(502, 'The AI model returned an empty response. Please try again.');
  }
  return text;
}
