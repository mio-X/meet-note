import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { expect, it } from 'vitest'

// Windows checks the file out with CRLF line endings
const config = readFileSync(join(__dirname, '../electron-builder.yml'), 'utf8').replaceAll('\r\n', '\n')

it('builds for Windows only', () => {
  expect(config).toMatch(/^win:$/m)
  for (const os of ['mac', 'linux', 'dmg']) expect(config).not.toMatch(new RegExp(`^${os}:$`, 'm'))
})

it('uninstalling on Windows never deletes the profile: it holds every meeting', () => {
  expect(config).toMatch(/^nsis:\n(?:  .*\n)*  deleteAppDataOnUninstall: false$/m)
  expect(config).not.toMatch(/deleteAppDataOnUninstall: true/)
})

it('the Windows build has a fixed file name', () => {
  expect(config).toContain('artifactName: MeetNote-windows-${arch}.${ext}')
})

it('carries the colour tray icons at both display scales', () => {
  expect(config).toContain('filter: ["tray-color*.png", "tray-recording*.png"]')
  for (const state of ['color', 'recording']) for (const theme of ['', '-dark']) for (const [scale, size] of [['', 16], ['@2x', 32]] as const) {
    const png = readFileSync(join(__dirname, '../resources', `tray-${state}${theme}${scale}.png`))
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([size, size])
  }
})

it("carries the speed check's clip", () => {
  expect(config.split(/^electronFuses:$/m)[0]).toContain('{ from: resources/speed, to: speed }')
})

it('platform packaging runs before signing through the shared afterPack hook', () => {
  expect(config).toMatch(/^afterPack: scripts\/after-pack\.cjs$/m)
})

it("sherpa-onnx's addon and libraries are kept outside app.asar, with only the Windows x64 build", () => {
  const unpack = config.match(/^asarUnpack:\n((?:  .*\n)*)/m)?.[1] ?? ''
  expect(unpack).toContain('"**/node_modules/sherpa-onnx-node/**"')
  expect(unpack).toContain('"**/node_modules/sherpa-onnx-*/**"')
  const dropped = config.match(/"!\*\*\/node_modules\/sherpa-onnx-\{([^}]+)\}\*\/\*\*"/)?.[1].split(',') ?? []
  expect(dropped.length).toBeGreaterThan(0)
  for (const d of dropped) { expect('win-x64'.startsWith(d)).toBe(false); expect('node'.startsWith(d)).toBe(false) }
  // signing covers the addon and its DLLs (Code Integrity blocks unsigned ones)
  expect(config).toContain('signExts: [".dll", ".node"]')
})

it('Meet Note: leaves the Burmese models out (they download from Settings), and onnxruntime outside app.asar with only its Windows x64 build', () => {
  expect(config).not.toContain('resources/burmese')
  const unpack = config.match(/^asarUnpack:\n((?:  .*\n)*)/m)?.[1] ?? ''
  expect(unpack).toContain('"**/node_modules/onnxruntime-node/**"')
  expect(config).toContain('"!**/node_modules/onnxruntime-node/bin/napi-v*/{linux,darwin}/**"')
  expect(config).toContain('"!**/node_modules/onnxruntime-node/bin/napi-v*/win32/arm64/**"')
})
