import React, { useState, useRef, useCallback } from 'react';
import NeuralNetwork from './components/NeuralNetwork';
import ErrorChart from './components/ErrorChart';
import {
  initNetwork, forwardPass, backprop, updateWeights, calcMSE
} from './utils/neuralNet';
import {
  Play, Square, RotateCcw, BrainCircuit, Activity,
  ChevronRight, ChevronLeft, Zap, AlertCircle
} from 'lucide-react';

// ─── Utility ──────────────────────────────────────────────────────────────────
const delay = (ms) => new Promise((res) => setTimeout(res, ms));
const parseInput = (str) => {
  if (!str) return [];
  let processed = str;
  // Heuristic: if there are semicolons, commas are decimals.
  if (str.includes(';')) {
    processed = str.replace(/,/g, '.');
  } else if (str.includes(',') && !str.includes('.')) {
    // If only commas and no dots, treat commas as decimals if they are between digits.
    processed = str.replace(/(\d),(\d)/g, '$1.$2');
  }
  return processed.split(/[^\d.]+/).filter(x => x.length > 0).map(parseFloat);
};

const INTER_EPOCH_DELAY = 20; // Reduced base delay

// ─── App ─────────────────────────────────────────────────────────────────────
function App() {
  // ── Configuration state ──────────────────────────────────────────────────
  const [archStr,      setArchStr]      = useState('2,4,3,1');
  const [inputStr,     setInputStr]     = useState('0.45,0.81');
  const [targetStr,    setTargetStr]    = useState('0.2');
  const [learningRate, setLearningRate] = useState(0.1);
  const [maxEpochs,    setMaxEpochs]    = useState(1000);
  const [configError,  setConfigError]  = useState('');

  // ── Network state ─────────────────────────────────────────────────────────
  const [network,      setNetwork]      = useState(null);
  const [networkReady, setNetworkReady] = useState(false);
  const [layers,       setLayers]       = useState([2, 4, 3, 1]);

  // ── Training state ────────────────────────────────────────────────────────
  const [epoch,        setEpoch]        = useState(0);
  const [currentError, setCurrentError] = useState(null);
  const [activations,  setActivations]  = useState(null);
  const [outputVec,    setOutputVec]    = useState(null);
  const [phase,        setPhase]        = useState('idle');
  const [activeLayer,  setActiveLayer]  = useState(-1);
  const [isTraining,   setIsTraining]   = useState(false);
  const [errorHistory, setErrorHistory] = useState([]);
  const [isComplete,   setIsComplete]   = useState(false);
  const [animDelay,    setAnimDelay]    = useState(250); // Default speed
  const [showAnim,     setShowAnim]     = useState(true); // Toggle animations

  // ── Refs ──────────────────────────────────────────────────────────────────
  const networkRef      = useRef(null);
  const epochRef        = useRef(0);
  const sampleRef       = useRef({ input: [], output: [] });
  const shouldStopRef   = useRef(false);
  const trainingLockRef = useRef(false);
  const lrRef           = useRef(0.1);

  // ────────────────────────────────────────────────────────────────────────────
  // CREATE NETWORK
  // ────────────────────────────────────────────────────────────────────────────
  const handleCreateNetwork = useCallback(() => {
    setConfigError('');

    // Parse architecture
    const rawArch = archStr.split(',').map((s) => parseInt(s.trim(), 10));
    if (rawArch.some(isNaN) || rawArch.some((n) => n <= 0) || rawArch.length < 2) {
      setConfigError('Arquitectura inválida. Usa formato: 2,4,3,1');
      return;
    }

    // Parse input & target
    const inputVec  = parseInput(inputStr);
    const targetVec = parseInput(targetStr);

    if (inputVec.some(isNaN) || inputVec.length === 0) {
      setConfigError('Vector de entrada inválido. Usa formato: 0.45,0.81');
      return;
    }
    if (targetVec.some(isNaN) || targetVec.length === 0) {
      setConfigError('Vector objetivo inválido. Usa formato: 0.2');
      return;
    }

    // Validate dimensions
    if (inputVec.length !== rawArch[0]) {
      setConfigError(`El vector de entrada tiene ${inputVec.length} valores, pero la arquitectura espera ${rawArch[0]}.`);
      return;
    }
    if (targetVec.length !== rawArch[rawArch.length - 1]) {
      setConfigError(`El vector objetivo tiene ${targetVec.length} valores, pero la capa de salida tiene ${rawArch[rawArch.length - 1]}.`);
      return;
    }

    // Initialize
    const net = initNetwork(rawArch);

    // Save to state and refs
    networkRef.current  = net;
    sampleRef.current   = { input: inputVec, output: targetVec };
    epochRef.current    = 0;
    lrRef.current       = learningRate;
    shouldStopRef.current = true; // stop any running loop

    setNetwork(net);
    setLayers(rawArch);
    setNetworkReady(true);
    setEpoch(0);
    setCurrentError(null);
    setActivations(null);
    setOutputVec(null);
    setPhase('idle');
    setActiveLayer(-1);
    setIsTraining(false);
    setIsComplete(false);
    setErrorHistory([]);
    trainingLockRef.current = false;
  }, [archStr, inputStr, targetStr, learningRate]);

  // ────────────────────────────────────────────────────────────────────────────
  // FORWARD PASS (animated, layer by layer)
  // ────────────────────────────────────────────────────────────────────────────
  const animateForward = useCallback(async (net, input) => {
    const { activations: acts, zs } = forwardPass(net, input);

    if (showAnim) {
      setPhase('forward');
      for (let i = 0; i < net.layers.length; i++) {
        if (shouldStopRef.current) break;
        setActivations(acts.slice(0, i + 1));
        setActiveLayer(i);
        if (animDelay > 0) await delay(animDelay);
      }
    } else {
      setActivations(acts);
    }

    return { acts, zs };
  }, [showAnim, animDelay]);

  // ────────────────────────────────────────────────────────────────────────────
  // BACKWARD PASS (animated, layer by layer)
  // ────────────────────────────────────────────────────────────────────────────
  const animateBackward = useCallback(async (net, acts, zs, target) => {
    const { dW, db } = backprop(net, acts, zs, target);
    const updatedNet = updateWeights(net, dW, db, lrRef.current);

    if (showAnim) {
      const L = net.layers.length;
      setPhase('backward');
      for (let i = L - 1; i >= 0; i--) {
        if (shouldStopRef.current) break;
        setActiveLayer(i);
        if (animDelay > 0) await delay(animDelay);
      }
    }

    return updatedNet;
  }, [showAnim, animDelay]);

  // ────────────────────────────────────────────────────────────────────────────
  // SINGLE EPOCH STEP (forward + backward)
  // ────────────────────────────────────────────────────────────────────────────
  const runEpochStep = useCallback(async () => {
    const net    = networkRef.current;
    const sample = sampleRef.current;
    if (!net) return;

    try {
      // Forward
      const { acts, zs } = await animateForward(net, sample.input);
      if (shouldStopRef.current) return;

      const output = acts[acts.length - 1];
      const mse    = calcMSE(output, sample.output);
      setOutputVec(output);
      setCurrentError(mse);

      // Backward
      const updatedNet = await animateBackward(net, acts, zs, sample.output);
      if (shouldStopRef.current) return;

      // Commit updated network
      networkRef.current = updatedNet;
      setNetwork(updatedNet);

      const e = epochRef.current + 1;
      epochRef.current = e;
      setEpoch(e);
      setErrorHistory((prev) => [...prev, { epoch: e, error: mse }]);
    } catch (err) {
      console.error('Error in runEpochStep:', err);
    } finally {
      setPhase('idle');
      setActiveLayer(-1);
    }
  }, [animateForward, animateBackward]);

  // ────────────────────────────────────────────────────────────────────────────
  // MANUAL FORWARD STEP
  // ────────────────────────────────────────────────────────────────────────────
  const handleForwardStep = useCallback(async () => {
    if (trainingLockRef.current || !networkRef.current) return;
    trainingLockRef.current = true;
    shouldStopRef.current   = false;
    try {
      const { acts } = await animateForward(networkRef.current, sampleRef.current.input);
      const output   = acts[acts.length - 1];
      setActivations(acts); // Ensure values are visible
      setOutputVec(output);
      setCurrentError(calcMSE(output, sampleRef.current.output));
    } catch (err) {
      console.error(err);
    } finally {
      setPhase('idle');
      setActiveLayer(-1);
      trainingLockRef.current = false;
    }
  }, [animateForward]);

  // ────────────────────────────────────────────────────────────────────────────
  // MANUAL BACKWARD STEP
  // ────────────────────────────────────────────────────────────────────────────
  const handleBackwardStep = useCallback(async () => {
    if (trainingLockRef.current || !networkRef.current) return;
    trainingLockRef.current = true;
    shouldStopRef.current   = false;
    try {
      const net    = networkRef.current;
      const sample = sampleRef.current;
      const { activations: acts, zs } = forwardPass(net, sample.input);
      setActivations(acts); // Ensure values are visible before/during animation
      const updatedNet = await animateBackward(net, acts, zs, sample.output);
      networkRef.current = updatedNet;
      setNetwork(updatedNet);

      const e = epochRef.current + 1;
      epochRef.current = e;
      setEpoch(e);
      const mse = calcMSE(acts[acts.length - 1], sample.output);
      setCurrentError(mse);
      setErrorHistory((prev) => [...prev, { epoch: e, error: mse }]);
    } catch (err) {
      console.error(err);
    } finally {
      setPhase('idle');
      setActiveLayer(-1);
      trainingLockRef.current = false;
    }
  }, [animateBackward]);

  // ────────────────────────────────────────────────────────────────────────────
  // RESET TRAVERSAL (keep weights, clear visuals)
  // ────────────────────────────────────────────────────────────────────────────
  const handleResetTraversal = useCallback(() => {
    shouldStopRef.current = true;
    setPhase('idle');
    setActiveLayer(-1);
    setActivations(null);
    setOutputVec(null);
    setIsTraining(false);
    trainingLockRef.current = false;
  }, []);

  // ────────────────────────────────────────────────────────────────────────────
  // FULL TRAINING LOOP
  // ────────────────────────────────────────────────────────────────────────────
  const startTraining = useCallback(async () => {
    if (trainingLockRef.current || !networkRef.current) return;
    trainingLockRef.current = true;
    shouldStopRef.current   = false;
    setIsTraining(true);

    try {
      let consecutiveStable = 0;
      let lastMSE = null;

      while (epochRef.current < maxEpochs) {
        if (shouldStopRef.current) break;
        await runEpochStep();
        if (shouldStopRef.current) break;

        // Convergence Check
        const currentMSE = networkRef.current ? calcMSE(
          forwardPass(networkRef.current, sampleRef.current.input).activations.slice(-1)[0],
          sampleRef.current.output
        ) : null;

        if (lastMSE !== null && currentMSE !== null) {
          const diff = Math.abs(lastMSE - currentMSE);
          if (diff < 0.0000001) { // Tolerance
            consecutiveStable++;
          } else {
            consecutiveStable = 0;
          }
        }
        lastMSE = currentMSE;

        if (consecutiveStable >= 15) { // Patience
          console.log('Convergencia alcanzada.');
          setIsComplete(true);
          break;
        }

        await delay(INTER_EPOCH_DELAY);
      }
      if (epochRef.current >= maxEpochs) {
        setIsComplete(true);
      }
    } catch (err) {
      console.error('Training loop error:', err);
    } finally {
      setIsTraining(false);
      setPhase('idle');
      setActiveLayer(-1);
      trainingLockRef.current = false;
    }
  }, [runEpochStep]);

  const stopTraining = useCallback(() => {
    shouldStopRef.current = true;
    setIsTraining(false);
    setPhase('idle');
    setActiveLayer(-1);
  }, []);

  // ── Derived values ──────────────────────────────────────────────────────────
  const statusText = phase === 'forward'
    ? '▶ FORWARD PASS'
    : phase === 'backward'
    ? '◀ BACKPROPAGATION'
    : isTraining
    ? '⏳ PROCESANDO...'
    : networkReady
    ? '⬜ LISTO'
    : '⚙ SIN CONFIGURAR';

  const statusColor = phase === 'forward'
    ? 'var(--accent-forward)'
    : phase === 'backward'
    ? 'var(--accent-backward)'
    : 'var(--text-secondary)';

  const errorColor = (currentError != null)
    ? (currentError < 0.01 ? '#2ecc71' : currentError < 0.1 ? '#f39c12' : '#e74c3c')
    : '#fff';

  // ── Render ──────────────────────────────────────────────────────────────────
  return (
    <div className="app-container">

      {/* ── Sidebar ── */}
      <aside className="sidebar">

        {/* Config Panel */}
        <div className="glass-card config-panel">
          <h1>Neural Studio</h1>
          <h2>Simulation Dashboard</h2>

          <div className="input-group">
            <label className="input-label">Arquitectura</label>
            <input
              id="input-architecture"
              className="input-field"
              value={archStr}
              onChange={(e) => setArchStr(e.target.value)}
              placeholder="ej: 2,4,3,1"
              disabled={isTraining}
            />
          </div>

          <div className="input-group">
            <label className="input-label">Vector de Entrada</label>
            <input
              id="input-vector"
              className="input-field"
              value={inputStr}
              onChange={(e) => setInputStr(e.target.value)}
              placeholder="ej: 0.45,0.81"
              disabled={isTraining}
            />
          </div>

          <div className="input-group">
            <label className="input-label">Vector Objetivo (target)</label>
            <input
              id="target-vector"
              className="input-field"
              value={targetStr}
              onChange={(e) => setTargetStr(e.target.value)}
              placeholder="ej: 0.2"
              disabled={isTraining}
            />
          </div>

          <div className="input-group">
            <label className="input-label">Learning Rate</label>
            <input
              id="input-lr"
              className="input-field"
              type="number"
              min="0.001"
              max="1"
              step="0.01"
              value={learningRate}
              onChange={(e) => {
                const raw = e.target.value.replace(',', '.');
                const v = parseFloat(raw);
                if (!isNaN(v)) {
                  setLearningRate(v);
                  lrRef.current = v;
                } else {
                  setLearningRate(e.target.value); // allow typing
                }
              }}
              disabled={isTraining}
            />
          </div>

          <div className="input-group">
            <label className="input-label">Límite de Épocas</label>
            <input
              id="input-max-epochs"
              className="input-field"
              type="number"
              min="1"
              max="10000"
              value={maxEpochs}
              onChange={(e) => setMaxEpochs(parseInt(e.target.value) || 0)}
              disabled={isTraining}
            />
          </div>

          {configError && (
            <div className="error-message">
              <AlertCircle size={14} />
              {configError}
            </div>
          )}

          <button
            id="btn-create-network"
            className="btn-primary btn-create"
            onClick={handleCreateNetwork}
            disabled={isTraining}
          >
            <Zap size={18} />
            Crear red e inicializar
          </button>
        </div>

        {/* Control Panel */}
        <div className={`glass-card control-panel ${!networkReady ? 'panel-disabled' : ''}`}>
          <div className="control-label">Control de Entrenamiento</div>

          <div className="btn-group">
            {/* Start / Stop */}
            {!isTraining ? (
              <button
                id="btn-start-training"
                className="btn-primary"
                onClick={startTraining}
                disabled={!networkReady || epochRef.current >= maxEpochs}
              >
                <Play size={16} fill="currentColor" />
                Start Training
              </button>
            ) : (
              <button
                id="btn-stop-training"
                className="btn-primary btn-stop"
                onClick={stopTraining}
              >
                <Square size={16} fill="currentColor" />
                Stop Training
              </button>
            )}

            {/* Forward step */}
            <button
              id="btn-forward-step"
              className="btn-secondary"
              onClick={handleForwardStep}
              disabled={isTraining || !networkReady}
              title="Solo forward pass"
            >
              <ChevronRight size={16} />
              Forward Paso
            </button>

            {/* Backward step */}
            <button
              id="btn-backward-step"
              className="btn-secondary"
              onClick={handleBackwardStep}
              disabled={isTraining || !networkReady}
              title="Backprop + actualizar pesos"
            >
              <ChevronLeft size={16} />
              Backward Paso
            </button>

            {/* Reset traversal */}
            <button
              id="btn-reset-traversal"
              className="btn-secondary"
              onClick={handleResetTraversal}
              disabled={isTraining}
            >
              <RotateCcw size={16} />
              Reiniciar Recorrido
            </button>
          </div>
        </div>

        {/* Speed Controls */}
        <div className="glass-card control-panel">
          <div className="control-label">Velocidad y Animación</div>
          
          <div className="input-group" style={{ marginBottom: '0.8rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.4rem' }}>
              <label className="input-label" style={{ margin: 0 }}>Retraso: {animDelay}ms</label>
              <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                {animDelay === 0 ? 'Turbo' : animDelay < 100 ? 'Rápido' : 'Normal'}
              </span>
            </div>
            <input 
              type="range" 
              min="0" 
              max="600" 
              step="10" 
              value={animDelay} 
              onChange={(e) => setAnimDelay(parseInt(e.target.value))}
              style={{ width: '100%', accentColor: 'var(--accent-forward)' }}
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', cursor: 'pointer' }} onClick={() => setShowAnim(!showAnim)}>
            <div style={{ 
              width: 36, height: 20, borderRadius: 10, 
              background: showAnim ? 'var(--accent-forward)' : '#334155',
              position: 'relative', transition: '0.3s'
            }}>
              <div style={{ 
                width: 14, height: 14, borderRadius: '50%', background: '#fff',
                position: 'absolute', top: 3, left: showAnim ? 19 : 3, transition: '0.3s'
              }} />
            </div>
            <span style={{ fontSize: '0.85rem', fontWeight: 500 }}>Mostrar Animaciones</span>
          </div>
        </div>

        {/* Stats */}
        <div className="glass-card stat-grid">
          <div className="stat-item">
            <div className="stat-label">Epoch</div>
            <div className="stat-value">{epoch}</div>
          </div>
          <div className="stat-item">
            <div className="stat-label">Error (MSE)</div>
            <div className="stat-value" style={{ color: errorColor }}>
              {currentError != null ? currentError.toFixed(6) : '—'}
            </div>
          </div>
          <div className="stat-item">
            <div className="stat-label">Output</div>
            <div className="stat-value" style={{ fontSize: '0.9rem' }}>
              {outputVec ? `[${outputVec.map(v => v.toFixed(4)).join(', ')}]` : '—'}
            </div>
          </div>
          <div className="stat-item">
            <div className="stat-label">Fase</div>
            <div className="stat-value" style={{ fontSize: '0.78rem', color: statusColor }}>
              {statusText}
            </div>
          </div>
        </div>

        {/* Results Summary */}
        {(isTraining || isComplete || outputVec) && (
          <div className={`glass-card results-summary ${isComplete ? 'complete' : ''}`}>
            <h3>{isComplete 
              ? (epochRef.current < maxEpochs ? '🎯 Convergencia Alcanzada' : '✔ Límite de Épocas') 
              : '🧠 Estado: Aprendiendo'}</h3>
            <div className="summary-details">
              <div className="summary-row">
                <span className="summary-label">✔ Output:</span>
                <span className="summary-value">
                  {outputVec ? outputVec.map(v => v.toFixed(4)).join(', ') : '...'}
                </span>
              </div>
              <div className="summary-row">
                <span className="summary-label">🎯 Target:</span>
                <span className="summary-value">
                  {sampleRef.current.output.join(', ')}
                </span>
              </div>
              <div className="summary-row">
                <span className="summary-label">📉 Error:</span>
                <span className="summary-value" style={{ color: errorColor }}>
                  {currentError != null ? currentError.toFixed(6) : '...'}
                </span>
              </div>
            </div>
          </div>
        )}

        {/* Error chart */}
        <div className="glass-card" style={{ flexGrow: 1, display: 'flex', flexDirection: 'column', minHeight: '280px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '1rem' }}>
            <Activity size={16} color="var(--accent-forward)" />
            <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>Convergencia del Error</span>
          </div>
          <ErrorChart data={errorHistory} />
        </div>
      </aside>

      {/* ── Main Stage ── */}
      <main className="main-stage">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <BrainCircuit size={30} color="var(--accent-forward)" />
            <div>
              <h3 style={{ fontSize: '1.4rem' }}>Network Architecture</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
                {networkReady
                  ? layers.join(' • ') + ' neurons'
                  : 'Configura la red en el panel izquierdo'}
              </p>
            </div>
          </div>

          {/* Status badge */}
          <div
            className="glass-card"
            style={{ padding: '0.5rem 1.25rem', borderColor: statusColor, transition: 'border-color 0.4s ease' }}
          >
            <span style={{ fontSize: '0.85rem', fontWeight: 700, color: statusColor, letterSpacing: '0.5px' }}>
              {statusText}
            </span>
          </div>
        </div>

        <NeuralNetwork
          key={layers.join(',')}
          layers={layers}
          phase={phase}
          activeLayer={activeLayer}
          activations={activations}
        />
      </main>
    </div>
  );
}

export default App;
