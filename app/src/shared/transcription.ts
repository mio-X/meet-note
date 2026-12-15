import { t } from './i18n'
/** Meet Note: what reads a recording transcribed again. auto: the Burmese model for Burmese, whisper (and Parakeet) for the rest */
export type TranscribeEngine = 'auto' | 'burmese' | 'burmese-openslr80' | 'nara' | 'raj' | 'whisper'
export const TRANSCRIBE_ENGINES: TranscribeEngine[] = ['auto', 'burmese', 'burmese-openslr80', 'nara', 'raj', 'whisper']
export const isTranscribeEngine = (x: unknown): x is TranscribeEngine => TRANSCRIBE_ENGINES.includes(x as TranscribeEngine)
export type TranscriptionState = 'manual' | 'preparing' | 'queued' | 'transcribing' | 'waiting-model' | 'waiting-recording' | 'stopped' | 'error' | 'done'
export const transcriptionBusy = (state?: TranscriptionState | null) => !!state && ['preparing','queued','transcribing','waiting-model','waiting-recording'].includes(state)
export function transcriptionLabel(state?: TranscriptionState | null) {
  return state === 'manual' ? t('You can transcribe this call when you are ready.') : state === 'preparing' ? t('Preparing audio…') : state === 'waiting-model' ? t('Waiting for the speech model') : state === 'waiting-recording' ? t('Waiting for recording to stop') : state === 'stopped' ? t('Transcription stopped.') : state === 'error' ? t("Yogurt couldn't transcribe this file.") : state && state !== 'done' ? t('Transcribing…') : undefined
}
