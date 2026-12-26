// Strict TypeScript Interfaces for EyeText AI / Face & Corneal Vision Studio

export type TrackingMode = "hybrid" | "iris" | "mouse";
export type MappingType = "tps" | "poly" | "bilinear";
export type GazeMotionState = "FIXATION" | "SACCADE" | "BLINK";
export type StudioStatusState =
  | "CONSENT_REQUIRED"
  | "OPTED_IN"
  | "CALIBRATING"
  | "LIVE_LOCK"
  | "RECALIBRATION_REQUIRED"
  | "PAUSED"
  | "MOUSE_TEST";

export interface PerEyeLock {
  left: boolean;
  right: boolean;
}

export interface GazeTickPacket {
  facePresent: boolean;
  gazeX: number;
  gazeY: number;
  blendGazeX?: number;
  blendGazeY?: number;
  yawDeg?: number;
  pitchDeg?: number;
  rollDeg?: number;
  mirrored?: boolean;
  avgBlink: number;
  earL?: number;
  earR?: number;
  ipdPx?: number;
  distanceCm?: number;
  faceWidthPct?: number;
  brightness?: number;
  sharpness?: number;
  perEyeLock?: PerEyeLock;
  frameDropCount?: number;
  confidence: number;
  fps: number;
  latencyMs: number;
  sourceEl?: HTMLVideoElement | HTMLImageElement;
  srcW?: number;
  srcH?: number;
  landmarks?: Array<{ x: number; y: number; z: number }>;
  theme?: Record<string, unknown>;
}

export interface CalibrationPointDiagnostic {
  targetX: number;
  targetY: number;
  predX: number;
  predY: number;
  residualX: number;
  residualY: number;
  errorNorm: number;
}

export interface AnonymizedCalibrationProfile {
  version: 2;
  anonymized: true;
  savedAt: string;
  mappingType: MappingType;
  sampleCount: number;
  meanGx: number;
  meanGy: number;
  stdGx: number;
  stdGy: number;
  wx: number[];
  wy: number[];
  tpsCenters: Array<{ zx: number; zy: number }> | null;
  driftX: number;
  driftY: number;
  meanErrorNorm: number;
  qualityLabel: string;
  gatePassed: boolean;
  pointDiagnostics: CalibrationPointDiagnostic[];
  outliersRejected?: number;
}

export interface PhraseEntry {
  label: string;
  text: string;
}

export interface FeatureFlags {
  useWorker: boolean;
  enableTpsMapping: boolean;
  accuracyGateStrict: boolean;
  enableEdgeLock: boolean;
  enableAutoHybrid: boolean;
}
