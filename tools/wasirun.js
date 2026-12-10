// T194: runs a WASI program on the host with Node.js (which has the legacy wasm exceptions wcc emits for setjmp)
// for host-side tests: node tools/wasirun.js [--dir DIR|GUEST::HOST]... [--argv0 NAME] [--rzenv] PROG.wasm [ARGS...]
// --rzenv: the environment ringzero gives a program (kernel/src/wasm.rs) instead of the host's
// Everything after PROG.wasm goes to the program as it is. The current directory is preopened as ".".
'use strict'
const fs = require('fs')
const path = require('path')
const { WASI } = require('wasi')

const argv = process.argv.slice(2)
const preopens = { '.': process.cwd() }
let argv0 = null, env = process.env
while (argv.length > 0 && argv[0].startsWith('--')) {
  const opt = argv.shift()
  if (opt === '--dir') {
    const d = argv.shift(), [guest, host] = d.includes('::') ? d.split('::') : [d, d]
    preopens[guest] = path.resolve(host)
  }
  else if (opt === '--argv0') argv0 = argv.shift()
  else if (opt === '--rzenv') env = { HOME: '/', PWD: '/', PATH: '/bin', TERM: 'dumb', PYTHON_BASIC_REPL: '1' }
  else throw new Error(`unknown option ${opt}`)
}
const prog = argv.shift()
const wasi = new WASI({ version: 'preview1', args: [argv0 || prog, ...argv], env, preopens,
                        returnOnExit: true })
const mod = new WebAssembly.Module(fs.readFileSync(prog))
const inst = new WebAssembly.Instance(mod, { wasi_snapshot_preview1: wasi.wasiImport })
process.exitCode = wasi.start(inst)
