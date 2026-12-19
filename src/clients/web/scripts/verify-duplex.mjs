// Opt-in integration probe. Run only against your private local Playground with GPU time reserved.
import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'
import { parseArgs } from 'node:util'
import { chromium } from 'playwright'

const { values } = parseArgs({ options: {
  wav: { type: 'string' }, port: { type: 'string', default: '17865' },
  at: { type: 'string', default: '0' }, out: { type: 'string', default: 'duplex-probe' },
} })
const offset = Number(values.at)
assert(Number.isFinite(offset) && offset >= 0 && /^\d+$/.test(values.port))
assert(values.wav, 'Specify --wav /path/to/question.wav, a short spoken question')
const base = 'http://127.0.0.1:' + values.port
const output = resolve(values.out)
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ headless: true, args: [
  '--disable-gpu', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
  '--autoplay-policy=no-user-gesture-required', '--use-file-for-fake-audio-capture=' + resolve(values.wav) + '%noloop',
] })
const page = await browser.newPage({ viewport: { width: 1460, height: 1000 }, locale: 'en-US' })
page.setDefaultTimeout(30000)
const events = []
const errors = []
page.on('pageerror', e => errors.push(e.message))
page.on('websocket', ws => ws.on('framereceived', ({ payload }) => {
  if (typeof payload !== 'string') return
  const event = JSON.parse(payload)
  const kind = event.event_type || event.type
  const { pcm, ...info } = event.payload || event
  if (['duplex.error', 'control.error'].includes(kind)) errors.push(info.message || info.error)
  events.push({ kind, received: Date.now(), ...info })
}))
const button = name => page.getByRole('button', { name, exact: true })
const video = page.locator('.dx-video video')
async function capture(name) {
  assert.equal(await page.evaluate(() => document.body.scrollWidth > innerWidth), false)
  await page.screenshot({ path: join(output, name + '.png'), fullPage: true })
}
async function send(question) {
  await page.locator('[aria-label="Ask ProStream"]').fill(question)
  await button('Send').click()
}
async function waitForAnswers(n) {
  await page.waitForFunction(count =>
    document.querySelectorAll('.dx-turn .dx-user').length >= count &&
    !document.querySelector('.dx-caret'), n)
}
try {
  await page.goto(base + '/#/playground?harness=prostream_duplex&source=sample')
  await page.waitForFunction(() => document.querySelector('.dx-video video')?.readyState >= 2)
  assert(await video.evaluate(el => el.duration) > offset + 14, 'Choose an earlier --at timestamp')
  await video.evaluate((el, start) => { el.currentTime = start }, offset)
  await page.waitForFunction(t => {
    const v = document.querySelector('.dx-video video')
    return v.readyState >= 2 && !v.seeking && v.currentTime >= t
  }, offset)
  await capture('preview')
  await button('Start stream').click()
  await page.locator('.dx-status[data-on="true"]').waitFor({ timeout: 190000 })
  await button('Voice output').click()
  await page.waitForFunction(t => document.querySelector('.dx-video video').currentTime > t, offset + 2.3)
  await send('详细描述画面中的人物、动作和物品，列出物体的颜色、位置，至少写八十个字。')
  await page.locator('.dx-turn .dx-caret').first().waitFor()
  await button('Microphone').click()
  await waitForAnswers(2)
  await button('Microphone').click()
  await page.waitForFunction(t => document.querySelector('.dx-video video').currentTime > t, offset + 12.3)
  await button('Pause stream').click()
  await send('第 ' + (offset + 3) + ' 秒时发生了什么？')
  await waitForAnswers(3)
  const history = events.filter(e => e.kind === 'duplex.turn' && e.lane === 'query').at(-1)
  assert(history.evidence.length > 0 && history.evidence.every(
    f => f.role === 'HISTORY' && f.seconds <= offset + 3 && f.seconds >= offset + 1
  ), 'The time-specific question must use a past frame')
  await page.locator('.dx-evidence').waitFor()
  const heights = await page.locator('.dx > section').evaluateAll(nodes => nodes.map(el => el.clientHeight))
  assert.equal(heights[0], heights[1])
  await capture('live')
  await button('Live memory').click()
  await page.locator('.dx-log .dx-turn').first().waitFor()
  await capture('memory')
  await button('Trace').click()
  await page.locator('.dx-trace summary').first().click()
  await capture('trace')
  const download = page.waitForEvent('download')
  await button('Export decisions').click()
  const path = join(output, 'decisions.jsonl')
  await (await download).saveAs(path)
  const { readFile } = await import('node:fs/promises')
  const rows = (await readFile(path, 'utf8')).trim().split('\n').map(line => JSON.parse(line))
  const original = events.filter(e => e.kind === 'duplex.turn' && e.lane === 'watch')
  assert(rows.length > 0)
  assert.deepEqual(rows.map(r => [r.turn, r.raw, r.ids]), original.map(r => [r.turn, r.raw, r.ids]))
  await button('Switch language').click()
  await button('原始决策').waitFor()
  assert.equal(await page.locator('.dx-trace summary').count(), Math.min(48, rows.length))
  await capture('trace-zh')
  await button('实时对话').click()
  await page.setViewportSize({ width: 390, height: 844 })
  await capture('live-mobile-zh')
  await page.setViewportSize({ width: 1460, height: 1000 })
  await button('切换语言').click()
  await button('Conversation').click()
  const first = events.find(e => e.kind === 'duplex.question')
  const stop = events.findIndex(e => e.kind === 'duplex.interrupt' && e.reason === 'speech')
  assert(stop >= 0 && events[stop].turns.includes(first.turn), 'Speech must interrupt the active question')
  assert(!events.slice(stop + 1).some(e => e.turn === first.turn), 'Old output resumed')
  assert(events.some(e => e.kind === 'duplex.transcript' && e.final && e.text))
  assert(events.some(e => e.kind === 'duplex.audio'))
  assert(events.some(e => e.kind === 'duplex.turn' && e.lane === 'watch' && e.muted))
  assert(events.filter(e => e.kind === 'duplex.turn' && e.lane === 'query' && e.text).length >= 2)
  await button('Interrupt').click()
  await button('Stop Session').click()
  await page.locator('.pg-current').waitFor({ state: 'hidden' })
  await page.locator('.dx-turn').first().waitFor({ state: 'detached' })
  await page.setViewportSize({ width: 390, height: 844 })
  await capture('mobile')
  const sid = events.find(e => e.kind === 'ready').session_id
  const session = await (await page.request.get(base + '/api/v2/sessions/' + sid)).json()
  assert.equal(session.session.active, false)
  assert.deepEqual(errors, [])
  console.log('Duplex probe passed', { events: events.length, heights })
} catch (e) {
  await page.screenshot({ path: join(output, 'failure.png'), fullPage: true })
  throw e
} finally {
  await writeFile(join(output, 'events.json'), JSON.stringify(events, null, 2))
  await browser.close()
}
