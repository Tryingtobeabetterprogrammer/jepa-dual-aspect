pragma circom 2.1.6;

include "circomlib/circuits/poseidon.circom";
include "circomlib/circuits/comparators.circom";

template PrivateBehavioralAttestation() {
    // Private witness values. The proof reveals only a pseudonymous commitment
    // and the public policy bounds, not the identity secret/class or risk score.
    signal input identitySecret;
    signal input identityClass;
    signal input riskScore;

    // Public policy/context inputs.
    signal input identityCommitment;
    signal input minimumIdentityClass;
    signal input maximumRisk;
    signal output approved;
    signal identityApproved;

    component commitment = Poseidon(2);
    commitment.inputs[0] <== identitySecret;
    commitment.inputs[1] <== identityClass;
    commitment.out === identityCommitment;

    component identityFloor = GreaterEqThan(8);
    identityFloor.in[0] <== identityClass;
    identityFloor.in[1] <== minimumIdentityClass;

    component identityUpper = LessThan(8);
    identityUpper.in[0] <== identityClass;
    identityUpper.in[1] <== 4;

    component riskGate = LessThan(16);
    riskGate.in[0] <== riskScore;
    riskGate.in[1] <== maximumRisk;

    identityApproved <== identityFloor.out * identityUpper.out;
    approved <== identityApproved * riskGate.out;
}

component main {public [identityCommitment, minimumIdentityClass, maximumRisk]} = PrivateBehavioralAttestation();
