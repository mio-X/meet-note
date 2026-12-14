/** Meet Note: speech models downloaded from Settings → Models instead of shipped in the installer */
export type SpeechModelState = 'missing' | 'downloading' | 'ready' | 'failed'
export type SpeechModelRow = { id: string; name: string; purpose: string; bytes: number; state: SpeechModelState; fraction?: number; error?: string }
export type SpeechModelResult = 'started' | 'removed' | 'missing' | 'busy' | 'failed'
