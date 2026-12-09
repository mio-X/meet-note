// Windows only (Meet Note): the Visual C++ runtime goes next to the app (windows-runtime.cjs)
module.exports = async context => {
  if (context.electronPlatformName === 'win32') await require('./windows-runtime.cjs')(context)
}
