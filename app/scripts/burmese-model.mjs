// Meet Note: fetches the Burmese speech model (freococo/myanmar_asr exported to ONNX by burmese/export_onnx.py) into
// resources/burmese, where the installer bundles it. The files are on this repository's burmese-model-v1 release,
// pinned here by sha256, so a build never ships anything else. The repository is private: the download needs a token
// (GITHUB_TOKEN or GH_TOKEN, as on GitHub Actions, or the GitHub CLI's own login).
// YOGURT_NO_BURMESE=1 leaves it out (the app then reads Burmese with whisper).
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const REPO = 'mio-X/meet-note'
const TOKENS = '515e83f71ce55ec8a02cfbfbff53902131e958db60c443fa459227f0c0801253'
/** the main model, and in openslr80/ its fine-tune on Google's OpenSLR-80 (offered by "Transcribe again with") */
export const MODELS = [
  { tag: 'burmese-model-v1', sub: '', files: { 'myanmar_asr.onnx': '0014121510b5c88ccce57598075f2902f21b7a75b7bde89f1a7c1cc02275300e', 'tokens.json': TOKENS } },
  { tag: 'burmese-model-openslr80-v1', sub: 'openslr80', files: { 'myanmar_asr.onnx': '083607306d0eb0cdb8b08bbd8e4ac9f2a1666ea7fc1a84f53dab439e3f57af03', 'tokens.json': TOKENS } },
]
export const FILES = MODELS[0].files

const here = dirname(fileURLToPath(import.meta.url))
const root = join(here, '..', 'resources', 'burmese')
const sha = (f) => createHash('sha256').update(readFileSync(f)).digest('hex')

function token() {
  if (process.env.GITHUB_TOKEN || process.env.GH_TOKEN) return process.env.GITHUB_TOKEN || process.env.GH_TOKEN
  try { return execFileSync('gh', ['auth', 'token'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim() } catch { return undefined }
}

async function main() {
  if (process.env.YOGURT_NO_BURMESE === '1') { console.log('Burmese model left out (YOGURT_NO_BURMESE=1)'); return }
  for (const m of MODELS) await fetchModel(m.tag, join(root, m.sub), m.files)
}

async function fetchModel(TAG, dir, FILES) {
  const missing = Object.entries(FILES).filter(([name, sum]) => !existsSync(join(dir, name)) || sha(join(dir, name)) !== sum)
  if (!missing.length) { console.log(`the Burmese model in ${dir} is up to date`); return }
  const auth = token()
  if (!auth) throw new Error(`the Burmese model needs a GitHub token to download from ${REPO} (set GITHUB_TOKEN, or sign in with gh auth login), or YOGURT_NO_BURMESE=1 to build without it`)
  const headers = { Authorization: `Bearer ${auth}`, 'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'meet-note-build' }
  const rel = await fetch(`https://api.github.com/repos/${REPO}/releases/tags/${TAG}`, { headers })
  if (!rel.ok) throw new Error(`the ${TAG} release could not be read (${rel.status})`)
  const assets = (await rel.json()).assets ?? []
  mkdirSync(dir, { recursive: true })
  for (const [name, sum] of missing) {
    const asset = assets.find((a) => a.name === name)
    if (!asset) throw new Error(`${name} is not on the ${TAG} release`)
    let res
    for (let i = 0; i < 3 && !res?.ok; i++) res = await fetch(asset.url, { headers: { ...headers, Accept: 'application/octet-stream' } }).catch(() => undefined)
    if (!res?.ok) throw new Error(`${name} could not be downloaded (${res?.status ?? 'no answer'})`)
    const part = join(dir, `${name}.part`)
    writeFileSync(part, Buffer.from(await res.arrayBuffer()))
    if (sha(part) !== sum) { rmSync(part); throw new Error(`${name}'s checksum is wrong`) }
    renameSync(part, join(dir, name))
    console.log(`fetched ${join(dir, name)}`)
  }
}

main().catch((e) => { console.error(e.message); process.exit(1) })
