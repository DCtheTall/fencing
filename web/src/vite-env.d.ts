/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Default elastic blade segment count when no `?segments=N` query param is given. */
  readonly VITE_BLADE_SEGMENTS?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
