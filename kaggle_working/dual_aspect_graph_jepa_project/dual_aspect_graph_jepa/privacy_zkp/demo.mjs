import fs from 'node:fs/promises';
import { randomBytes } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as snarkjs from 'snarkjs';
import { buildPoseidon } from 'circomlibjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const build = path.join(here, 'build');
const wasm = path.join(build, 'attestation_js', 'attestation.wasm');
const zkey = path.join(build, 'attestation_final.zkey');
const vkeyPath = path.join(build, 'verification_key.json');
const ptau = path.join(build, 'pot12_final.ptau');
const cli = path.join(here, 'node_modules', 'snarkjs', 'build', 'cli.cjs');

await fs.mkdir(build, { recursive: true });
if (!(await exists(wasm))) throw new Error('Build circuit first: npm run build');
if (!(await exists(zkey)) || !(await exists(vkeyPath))) {
  // Demo-only local ceremony. Production must use a publicly verifiable
  // multi-party ceremony with independently generated contributions.
  const ptau0 = path.join(build, 'pot12_0000.ptau');
  const ptau1 = path.join(build, 'pot12_0001.ptau');
  const zkey0 = path.join(build, 'attestation_0000.zkey');
  runCli(['powersoftau', 'new', 'bn128', '12', ptau0]);
  runCli(['powersoftau', 'contribute', ptau0, ptau1, '--name=local-demo', '-e=' + randomBytes(32).toString('hex')]);
  runCli(['powersoftau', 'prepare', 'phase2', ptau1, ptau]);
  runCli(['groth16', 'setup', path.join(build, 'attestation.r1cs'), ptau, zkey0]);
  runCli(['zkey', 'contribute', zkey0, zkey, '--name=local-demo', '-e=' + randomBytes(32).toString('hex')]);
  runCli(['zkey', 'export', 'verificationkey', zkey, vkeyPath]);
}

const poseidon = await buildPoseidon();
const F = poseidon.F;
const privateWitness = {
  identitySecret: '9876543210123456789',
  identityClass: '2',
  riskScore: '17',
};
const identityCommitment = F.toString(poseidon([
  BigInt(privateWitness.identitySecret), BigInt(privateWitness.identityClass),
]));
const publicPolicy = {
  identityCommitment,
  minimumIdentityClass: '1',
  maximumRisk: '40',
};
const input = { ...privateWitness, ...publicPolicy };

const { proof, publicSignals } = await snarkjs.groth16.fullProve(
  input, wasm, zkey,
);
const verificationKey = JSON.parse(await fs.readFile(vkeyPath, 'utf8'));
const verified = await snarkjs.groth16.verify(verificationKey, publicSignals, proof);
if (!verified) throw new Error('Groth16 proof verification failed');
if (publicSignals[0] !== '1') throw new Error('Valid witness did not satisfy authorization policy');

const invalidInput = { ...input, riskScore: '55' };
const invalidResult = await snarkjs.groth16.fullProve(invalidInput, wasm, zkey);
const invalidProofVerified = await snarkjs.groth16.verify(
  verificationKey, invalidResult.publicSignals, invalidResult.proof,
);
const deniedAboveRiskThreshold = invalidProofVerified && invalidResult.publicSignals[0] === '0';
if (!deniedAboveRiskThreshold) throw new Error('Circuit failed to deny a risk score above policy');

await fs.writeFile(path.join(build, 'demo_result.json'), JSON.stringify({
  verified,
  publicSignals,
  privateSignalsDisclosed: false,
  invalidRiskWitnessDenied: deniedAboveRiskThreshold,
  proofJsonBytes: Buffer.byteLength(JSON.stringify(proof)),
  setup: 'INSECURE single-party local demonstration only',
}, null, 2) + '\n');
console.log('Groth16 demo verified; above-threshold risk yields approved=0.');
console.log('Public signals:', publicSignals);
console.log('Proof JSON bytes (not compressed proof size):', Buffer.byteLength(JSON.stringify(proof)));
process.exit(0);

async function exists(p) {
  try { await fs.access(p); return true; } catch { return false; }
}

function runCli(args) {
  execFileSync(process.execPath, [cli, ...args], { stdio: 'inherit' });
}
