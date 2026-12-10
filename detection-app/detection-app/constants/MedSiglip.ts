// RAW8 class order the MedSigLIP classifier head was trained on -- must match
// thesis/lupi_abstention_medsiglip_val_test_milk10k.ipynb cell fead4e68 (MS_LABELS) exactly,
// the export script thesis/export_mobile/build_combined_model.py uses the same order.
export const MS_LABELS = ['AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCCKA', 'VASC'] as const;

export const MS_LABELS_UA: Record<(typeof MS_LABELS)[number], string> = {
  AKIEC: 'актинічного кератозу',
  BCC: 'базальноклітинної карциноми',
  BKL: 'доброякісного кератозу',
  DF: 'дерматофіброми',
  MEL: 'меланоми',
  NV: 'родимки',
  SCCKA: 'плоскоклітинної карциноми',
  VASC: 'судинної патології',
};

const MS_MAL = new Set(['BCC', 'MEL', 'SCCKA', 'AKIEC']);
export const IS_MALIGNANT: Record<string, boolean> = Object.fromEntries(
  MS_LABELS.map((l) => [l, MS_MAL.has(l)])
);

// Model input: MedSigLIP-448 expects pixel_values resized to 448x448, rescaled 1/255, then
// normalized with mean=0.5/std=0.5 per channel (SiglipImageProcessor config), i.e. x/127.5 - 1.
export const MODEL_IMG_SIZE = 448;

// Attention-pooling map is 1024 patch tokens = 32x32 grid (448 / patch_size=14 = 32).
export const ATTN_GRID = 32;

// LUPI unfreeze-tail (K=1, full+optuna) abstention signal, per the thesis's recommended
// deployment point: alpha=23% abstention budget -> threshold ~=0.204.
// At this threshold: sensitivity=0.950, specificity=0.707, F1=0.923 (from the thesis eval).
export const LUPI_THRESHOLD = 0.204;
export const LUPI_OPERATING_POINT = {
  abstainBudget: 0.23,
  sensitivity: 0.95,
  specificity: 0.707,
  f1: 0.923,
};

// Where to load the .tflite model from. The exported combined model is ~1.7GB (fp32) --
// too large to bundle as a git/app-store asset, so it's loaded from a URL at runtime instead
// of via require(...). For on-device testing, serve it from your laptop on the same LAN
// (e.g. `cd thesis/export_mobile && python3 -m http.server 8787`) and point this at it, or
// push the file to the device's filesystem and use a `file://` URL.
export const MODEL_URL = 'http://192.168.0.203:8787/medsiglip_lupi_edge.tflite';
