// Only manifests included in this Web build can supply components. Never
// evaluate a URL or a module name supplied by a server or a scenario.
const manifests = import.meta.glob('./*/manifest.{js,jsx,ts,tsx}', { eager: true, import: 'default' })
const plugins = new Map()
for (const plugin of Object.values(manifests)) {
  if (!plugin.id || plugins.has(plugin.id)) throw new Error('Invalid or duplicate Harness UI plugin')
  plugins.set(plugin.id, plugin)
}

export function pluginFor(harnessId) {
  return plugins.get(harnessId)
}
