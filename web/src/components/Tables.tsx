import { useT } from '../i18n'

// Static spec-sheet data. Single source of truth is the repository README /
// encoding.rs — keep in lockstep when encodings change.
const ENCODINGS: { name: string; vendor: string; models: string; vocab: string }[] = [
  { name: 'o200k_base', vendor: 'OpenAI', models: 'GPT-4o, GPT-4.1, GPT-5–5.6 (Sol/Terra/Luna), GPT-6.x (unconfirmed), o1, o3, o4-mini', vocab: '199,998' },
  { name: 'o200k_harmony', vendor: 'OpenAI', models: 'gpt-oss (harmony chat format)', vocab: '199,998' },
  { name: 'cl100k_base', vendor: 'OpenAI', models: 'GPT-4, GPT-3.5 Turbo, text-embedding-*', vocab: '100,256' },
  { name: 'p50k_base / p50k_edit', vendor: 'OpenAI', models: 'text-davinci-002/003, code-davinci', vocab: '50,256' },
  { name: 'r50k_base / gpt2', vendor: 'OpenAI', models: 'GPT-3 era, GPT-2', vocab: '50,256' },
  { name: 'llama3', vendor: 'Meta', models: 'Llama 3.x', vocab: '128,000' },
  { name: 'llama4', vendor: 'Meta', models: 'Llama 4, Muse', vocab: '200,000' },
  { name: 'deepseek_v3', vendor: 'DeepSeek', models: 'DeepSeek V3, R1', vocab: '128,000' },
  { name: 'deepseek_v4', vendor: 'DeepSeek', models: 'DeepSeek V4 Pro / Flash, V4.1 Flash', vocab: '128,000' },
  { name: 'qwen2', vendor: 'Alibaba', models: 'Qwen 2.5 / 3', vocab: '151,643' },
  { name: 'qwen3_5', vendor: 'Alibaba', models: 'Qwen 3.5 – 3.8, Qwen 4 (unconfirmed)', vocab: '248,044' },
  { name: 'mistral_v3', vendor: 'Mistral', models: 'Mistral / Mixtral, Large 3, Small 4 (Tekken)', vocab: '131,072' },
  { name: 'mistral_v15', vendor: 'Mistral', models: 'Mistral Large 4 (Tekken v15)', vocab: '204,800' },
  { name: 'kimi_k2', vendor: 'Moonshot', models: 'Kimi K2 / K2.5 / K2.6', vocab: '163,584' },
  { name: 'kimi_k3', vendor: 'Moonshot', models: 'Kimi K3 / K3.1', vocab: '163,584' },
  { name: 'glm4', vendor: 'Zhipu', models: 'GLM-4.5 / 4.6 / 4.7', vocab: '151,329' },
  { name: 'glm5', vendor: 'Zhipu', models: 'GLM-5 / 5.1 / 5.2 / 5.3', vocab: '154,820' },
  { name: 'minimax_m2', vendor: 'MiniMax', models: 'MiniMax M2.x / M3 / M3.1', vocab: '200,000' },
]

export function EncodingTable() {
  const t = useT()
  return (
    <div className="tablewrap">
      <table>
        <thead>
          <tr>
            <th>{t('enc.col.encoding')}</th>
            <th>{t('enc.col.vendor')}</th>
            <th>{t('enc.col.models')}</th>
            <th>{t('enc.col.vocab')}</th>
          </tr>
        </thead>
        <tbody>
          {ENCODINGS.map((e) => (
            <tr key={e.name}>
              <td className="mono">{e.name}</td>
              <td>{e.vendor}</td>
              <td>{e.models}</td>
              <td className="mono">{e.vocab}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

// Benchmark data — one full pass over the corpus, cl100k_base, warmup then
// median of 9 rounds, token outputs asserted identical across implementations
// before anything is timed. Corpora are byte-identical in every harness.
//   browser — Apple M6 Mac mini, Chromium: `npm run bench` in web/
//   native  — Apple M6 Mac mini, single thread: `TIKTOKEN_THREADS=1 cargo run -p bench-compare`;
//             fastokens from a separate same-process harness
// Corpus labels are i18n'd; the numbers are not.

const BROWSER: { key: string; ours: string; fast: string; gpt: string; js: string }[] = [
  { key: 'zh', ours: '3.4 µs', fast: '5.0 µs', gpt: '26.5 µs', js: '4,590 µs' },
  { key: 'ja', ours: '2.9 µs', fast: '5.3 µs', gpt: '21.4 µs', js: '8,820 µs' },
  { key: 'uni', ours: '4.6 µs', fast: '5.3 µs', gpt: '32.6 µs', js: '2,620 µs' },
  { key: 'varied', ours: '4.5 µs', fast: '4.8 µs', gpt: '31.5 µs', js: '2,050 µs' },
  { key: 'ascii', ours: '38.6 µs', fast: '78.5 µs', gpt: '230 µs', js: '4,560 µs' },
  { key: 'code', ours: '4.0 µs', fast: '7.1 µs', gpt: '25.9 µs', js: '527 µs' },
]

const NATIVE: { key: string; ours: string; fastokens: string; rs: string; py: string }[] = [
  { key: 'zh', ours: '1.4 µs', fastokens: '6.2 µs', rs: '71.7 µs', py: '81.9 µs' },
  { key: 'ja', ours: '1.2 µs', fastokens: '12.9 µs', rs: '86.7 µs', py: '96.0 µs' },
  { key: 'uni', ours: '1.9 µs', fastokens: '3.3 µs', rs: '80.2 µs', py: '87.5 µs' },
  { key: 'varied', ours: '2.1 µs', fastokens: '4.3 µs', rs: '64.7 µs', py: '74.9 µs' },
  { key: 'ascii', ours: '15.9 µs', fastokens: '30.1 µs', rs: '701 µs', py: '823 µs' },
  { key: 'code', ours: '1.5 µs', fastokens: '3.2 µs', rs: '115 µs', py: '129 µs' },
]

export function BrowserPerfTable() {
  const t = useT()
  return (
    <div className="tablewrap">
      <table className="perftable">
        <thead>
          <tr>
            <th>{t('perf.col.input')}</th>
            <th>tiktoken (wasm)</th>
            <th>tiktoken-fast 0.1</th>
            <th>gpt-tokenizer 4.1</th>
            <th>js-tiktoken 1.0</th>
          </tr>
        </thead>
        <tbody>
          {BROWSER.map((r) => (
            <tr key={r.key}>
              <td>{t(`perf.corpus.${r.key}`)}</td>
              <td>
                <span className="hl">{r.ours}</span>
              </td>
              <td className="mono">{r.fast}</td>
              <td className="mono">{r.gpt}</td>
              <td className="mono">{r.js}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function NativePerfTable() {
  const t = useT()
  return (
    <div className="tablewrap">
      <table className="perftable">
        <thead>
          <tr>
            <th>{t('perf.col.input')}</th>
            <th>tiktoken</th>
            <th>fastokens 0.3</th>
            <th>tiktoken-rs 0.12</th>
            <th>Python tiktoken 0.14</th>
          </tr>
        </thead>
        <tbody>
          {NATIVE.map((r) => (
            <tr key={r.key}>
              <td>{t(`perf.corpus.${r.key}`)}</td>
              <td>
                <span className="hl">{r.ours}</span>
              </td>
              <td className="mono">{r.fastokens}</td>
              <td className="mono">{r.rs}</td>
              <td className="mono">{r.py}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
