import { initNetwork, forwardPass, backprop, updateWeights } from '../src/utils/neuralNet.js';

const layers = [2, 4, 3, 1];
const network = initNetwork(layers);
const input = [0.45, 0.81];
const target = [0.2];

console.log('Testing forward pass...');
const { activations, zs } = forwardPass(network, input);
console.log('Activations:', activations.length);

console.log('Testing backprop...');
const { dW, db } = backprop(network, activations, zs, target);
console.log('dW layers:', dW.length);

console.log('Testing update weights...');
const updatedNetwork = updateWeights(network, dW, db, 0.1);
console.log('Updated network weights:', updatedNetwork.weights.length);

console.log('Test complete.');
