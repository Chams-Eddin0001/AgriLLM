export type UILang = "ar" | "fr" | "en";

export interface Conversation {
  id: string;
  title: string;
  lang: string;
  pinned: number;
  created_at: string;
  updated_at: string;
}

export interface ReasoningStep {
  step: string;
  detail: string;
}

export interface RagSource {
  doc_id: string;
  title: string;
  source: string;
  score: number;
}

export interface WebSource {
  title: string;
  url: string;
  domain: string;
  published_at?: string | null;
  fetched_at: string;
  snippet?: string;
}

export interface MemoryProposal {
  category: string;
  key: string;
  value: string;
}

export interface DiagnosisResult {
  is_plant: boolean;
  crop?: string | null;
  likely_disease?: string | null;
  confidence: number;
  visible_signs: string[];
  candidates: {
    disease_id: string;
    display_name: string;
    likelihood: string;
    matching_signs: string;
  }[];
  diagnosis_status: string;
  symptoms: string[];
  cure: {
    organic: string[];
    chemical: string[];
    prevention: string[];
  };
  needs_better_photo: boolean;
  disclaimer: string;
}

export interface MessageMetadata {
  reasoning?: ReasoningStep[];
  sources?: {
    rag?: RagSource[];
    web?: WebSource[];
    docs?: { filename: string; snippet: string }[];
  };
  unverified_claims?: string[];
  memory_used?: boolean;
  memory_proposals?: MemoryProposal[];
  diagnosis?: DiagnosisResult;
  attachment_id?: string;
  attachment_names?: string[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  metadata?: MessageMetadata;
  created_at?: string;
}

export interface UserProfile {
  id: string;
  email: string;
  display_name: string;
  ui_lang: UILang;
  theme: "light" | "dark";
  memory_enabled: boolean;
  is_guest?: boolean;
}
