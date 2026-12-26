// Pure ESM AAC Suite: Customizable Phrase Banks, Local Next-Word Prediction,
// Undo/Redo Typing History, Scroll Inertia, and Safe Staging Feature Flags.

export const DEFAULT_FEATURE_FLAGS = Object.freeze({
  useWorker: true,
  enableTpsMapping: true,
  accuracyGateStrict: true,
  enableEdgeLock: true,
  enableAutoHybrid: true,
});

export const DEFAULT_PHRASE_BANKS = {
  Daily: [
    { label: "👋 Hello", text: "Hello" },
    { label: "✅ Yes", text: "Yes" },
    { label: "❌ No", text: "No" },
    { label: "🙏 Thank you", text: "Thank you" },
    { label: "😊 I am good", text: "I am doing good" },
    { label: "⏳ One moment", text: "Please wait one moment" },
  ],
  "Care / Help": [
    { label: "💧 Water", text: "I need water" },
    { label: "🆘 Help", text: "Please help me" },
    { label: "😣 Discomfort", text: "I am uncomfortable" },
    { label: "📞 Call family", text: "Please call my family" },
    { label: "😴 Rest", text: "I want to rest" },
    { label: "🔆 Light", text: "Please adjust the light" },
  ],
  "Study / Work": [
    { label: "💻 Open code", text: "Please open VS Code" },
    { label: "📖 Read next", text: "Scroll down and read next" },
    { label: "✍️ Repeat", text: "Can you repeat that" },
    { label: "👍 Done", text: "Looks good, done" },
    { label: "⏸ Break", text: "Let's take a short break" },
    { label: "❓ Explain", text: "Please explain this step" },
  ],
  Custom: [],
};

const STORAGE_KEY_BANKS = "eyetext_aac_banks_v1";
const STORAGE_KEY_CAL = "eyetext_cal_profile_v2";
const STORAGE_KEY_FLAGS = "eyetext_feature_flags_v1";

export function loadFeatureFlags() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_FLAGS);
    if (!raw) return { ...DEFAULT_FEATURE_FLAGS };
    return { ...DEFAULT_FEATURE_FLAGS, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT_FEATURE_FLAGS };
  }
}

export function saveFeatureFlags(flags) {
  try {
    localStorage.setItem(STORAGE_KEY_FLAGS, JSON.stringify(flags));
  } catch {}
}

export function loadPhraseBanks() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_BANKS);
    if (!raw) return structuredClone(DEFAULT_PHRASE_BANKS);
    const parsed = JSON.parse(raw);
    return {
      ...structuredClone(DEFAULT_PHRASE_BANKS),
      ...parsed,
      Custom: Array.isArray(parsed.Custom) ? parsed.Custom : [],
    };
  } catch {
    return structuredClone(DEFAULT_PHRASE_BANKS);
  }
}

export function savePhraseBanks(banks) {
  try {
    localStorage.setItem(STORAGE_KEY_BANKS, JSON.stringify(banks));
  } catch {}
}

export function saveLocalCalibrationProfile(profile) {
  try {
    localStorage.setItem(STORAGE_KEY_CAL, JSON.stringify(profile));
    return true;
  } catch {
    return false;
  }
}

export function loadLocalCalibrationProfile() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_CAL);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function clearLocalCalibrationProfile() {
  try {
    localStorage.removeItem(STORAGE_KEY_CAL);
  } catch {}
}

// Fast local bigram + vocabulary predictor (zero network, <1 ms)
const BIGRAMS = {
  "": ["Hello", "I", "Please", "Yes", "Thank", "Can"],
  hello: ["everyone", "how", "friend", "there"],
  i: ["need", "am", "want", "feel", "would"],
  please: ["help", "give", "scroll", "open", "wait", "call"],
  need: ["water", "help", "rest", "medicine", "break"],
  am: ["good", "fine", "tired", "ready", "uncomfortable"],
  want: ["water", "to", "help", "rest"],
  thank: ["you", "so", "very"],
  how: ["are", "is", "can"],
  can: ["you", "we", "I"],
  open: ["code", "browser", "notes"],
  looks: ["good", "great", "correct"],
};

const VOCAB = [
  "HELLO", "HELP", "WATER", "THANK", "YOU", "PLEASE", "YES", "NO", "WAIT",
  "OPEN", "CLOSE", "GOOD", "READY", "REST", "SCROLL", "NEXT", "BACK",
  "CALL", "FAMILY", "READ", "TODAY", "HOME", "DONE", "STOP", "START",
];

/** Return up to `limit` instant local next-word or word-completion suggestions. */
export function predictNextWords(text = "", customPhrases = [], limit = 5) {
  const trimmed = String(text);
  const endsWithSpace = /\s$/.test(trimmed) || trimmed.trim() === "";
  const tokens = trimmed.trim().split(/\s+/).filter(Boolean);

  if (endsWithSpace) {
    const last = (tokens[tokens.length - 1] || "").toLowerCase().replace(/[^a-z]/g, "");
    const base = BIGRAMS[last] || ["please", "yes", "no", "help", "good"];
    const customWords = customPhrases
      .map((p) => (typeof p === "string" ? p : p.text))
      .filter(Boolean)
      .slice(0, 2);
    return [...new Set([...base, ...customWords])].slice(0, limit);
  }

  const prefix = (tokens[tokens.length - 1] || "").toUpperCase();
  const matches = VOCAB.filter((w) => w.startsWith(prefix) && w !== prefix);
  return matches.slice(0, limit);
}

/** Undo/Redo stack for hands-free AAC typing safety. */
export class MessageHistory {
  constructor(initial = "", maxDepth = 40) {
    this.undoStack = [initial];
    this.redoStack = [];
    this.maxDepth = maxDepth;
  }

  push(value) {
    const v = String(value);
    if (this.undoStack[this.undoStack.length - 1] === v) return;
    this.undoStack.push(v);
    if (this.undoStack.length > this.maxDepth) this.undoStack.shift();
    this.redoStack.length = 0;
  }

  canUndo() {
    return this.undoStack.length > 1;
  }

  canRedo() {
    return this.redoStack.length > 0;
  }

  undo() {
    if (!this.canUndo()) return this.undoStack[this.undoStack.length - 1];
    this.redoStack.push(this.undoStack.pop());
    return this.undoStack[this.undoStack.length - 1];
  }

  redo() {
    if (!this.canRedo()) return this.undoStack[this.undoStack.length - 1];
    const next = this.redoStack.pop();
    this.undoStack.push(next);
    return next;
  }
}

/** Smooth momentum scroll inertia helper for gaze edge-scrolling. */
export class ScrollInertia {
  constructor({ maxVel = 18, accel = 2.4, damping = 0.84 } = {}) {
    this.velocity = 0;
    this.maxVel = maxVel;
    this.accel = accel;
    this.damping = damping;
  }

  step(zone) {
    if (zone === "up") this.velocity = Math.max(-this.maxVel, this.velocity - this.accel);
    else if (zone === "down") this.velocity = Math.min(this.maxVel, this.velocity + this.accel);
    else this.velocity *= this.damping;
    if (Math.abs(this.velocity) < 0.4) {
      this.velocity = 0;
      return 0;
    }
    return Math.round(this.velocity);
  }

  reset() {
    this.velocity = 0;
  }
}
