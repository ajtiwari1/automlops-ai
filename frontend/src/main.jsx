import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './styles.css'

const API_BASE = ''

async function api(path, options = {}) {
  const token = sessionStorage.getItem('automlops_token')
  const headers = new Headers(options.headers || {})
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (!(options.body instanceof FormData) && options.body) {
    headers.set('Content-Type', 'application/json')
  }
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers })
  const text = await response.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = text }
  if (!response.ok) {
    const detail = data?.detail ?? data?.message
    const message = typeof detail === 'string'
      ? detail
      : detail != null
        ? JSON.stringify(detail)
        : `Request failed (${response.status})`
    throw new Error(message)
  }
  return data
}

async function downloadFile(path, formData, filename) {
  const headers = new Headers()
  const token = sessionStorage.getItem('automlops_token')
  if (token) headers.set('Authorization', 'Bearer ' + token)

  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers,
    body: formData,
  })

  if (!response.ok) {
    const data = await response.json().catch(() => null)
    const detail = data?.detail ?? data?.message
    throw new Error(
      typeof detail === 'string'
        ? detail
        : detail != null
          ? JSON.stringify(detail)
          : `Request failed (${response.status})`,
    )
  }

  const blob = await response.blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  URL.revokeObjectURL(url)
}

function formatDate(value) {
  if (!value) return '—'
  return new Intl.DateTimeFormat('en', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))
}

function bytes(value) {
  if (!value) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.min(Math.floor(Math.log(value) / Math.log(1024)), units.length - 1)
  return `${(value / 1024 ** i).toFixed(i ? 1 : 0)} ${units[i]}`
}

function Icon({ name }) {
  const icons = {
    grid: '▦', database: '◫', cpu: '◆', rocket: '↗', chart: '⌁', settings: '⚙', upload: '↑', check: '✓', external: '↗', predict: '✦'
  }
  return <span className="icon">{icons[name] || '•'}</span>
}

function Status({ value }) {
  const status = String(value || 'unknown').toLowerCase()
  return <span className={`status ${status.includes('healthy') || status === 'completed' || status === 'ready' || status === 'stable' || status === 'approved' || status === 'registered' ? 'ok' : status.includes('fail') || status === 'rejected' ? 'bad' : 'warn'}`}><i />{value || 'unknown'}</span>
}

function App() {
  const [page, setPage] = useState('Overview')
  const [token, setToken] = useState(sessionStorage.getItem('automlops_token') || '')
  const [toast, setToast] = useState(null)

  function notify(message, type = 'success') {
    setToast({ message, type })
    setTimeout(() => setToast(null), 4500)
  }

  function saveToken(value) {
    setToken(value)
    if (value) sessionStorage.setItem('automlops_token', value)
    else sessionStorage.removeItem('automlops_token')
  }

  const nav = [
    ['Overview', 'grid'], ['Datasets', 'database'], ['Training', 'cpu'],
    ['Registry', 'check'], ['Deployments', 'rocket'], ['Predict', 'predict'], ['Monitoring', 'chart']
  ]

  return (
    <div className="shell">
      <aside>
        <div className="brand"><div className="brandmark">A</div><div><strong>AutoMLOps</strong><small>AI platform</small></div></div>
        <nav>{nav.map(([label, icon]) => <button key={label} className={page === label ? 'active' : ''} onClick={() => setPage(label)}><Icon name={icon} />{label}</button>)}</nav>
        <button className="settings" onClick={() => setPage('Settings')}><Icon name="settings" />Settings</button>
      </aside>
      <main>
        <header><div><p className="eyebrow">CONTROL PLANE</p><h1>{page}</h1></div><div className="header-actions"><a href="/docs" target="_blank" rel="noreferrer">API docs <Icon name="external" /></a><div className="avatar">AT</div></div></header>
        <div className="content">
          {page === 'Overview' && <Overview notify={notify} />}
          {page === 'Datasets' && <Datasets notify={notify} />}
          {page === 'Training' && <Training notify={notify} />}
          {page === 'Registry' && <Registry notify={notify} />}
          {page === 'Deployments' && <Deployments notify={notify} />}
          {page === 'Predict' && <PredictionConsole notify={notify} />}
          {page === 'Monitoring' && <Monitoring notify={notify} />}
          {page === 'Settings' && <Settings token={token} saveToken={saveToken} notify={notify} />}
        </div>
      </main>
      {toast && <div className={`toast ${toast.type}`}>{toast.type === 'error' ? '!' : '✓'}<span>{toast.message}</span></div>}
    </div>
  )
}

function Panel({ title, subtitle, action, children, className = '' }) {
  return <section className={`panel ${className}`}><div className="panel-head"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{action}</div>{children}</section>
}

function Overview({ notify }) {
  const [health, setHealth] = useState(null)
  const [datasets, setDatasets] = useState([])
  const [deployments, setDeployments] = useState([])
  useEffect(() => {
    Promise.all([api('/health/ready'), api('/api/v1/datasets'), api('/api/v1/deployments')])
      .then(([h, d, p]) => { setHealth(h); setDatasets(d.datasets || []); setDeployments(p.deployments || []) })
      .catch(e => notify(e.message, 'error'))
  }, [])
  return <>
    <div className="metric-grid">
      <Metric label="Platform status" value={health?.status === 'ready' ? 'Operational' : 'Checking'} detail="All dependencies" tone="green" />
      <Metric label="Datasets" value={datasets.length} detail="Registered datasets" />
      <Metric label="Deployments" value={deployments.length} detail={`${deployments.filter(d => d.status === 'healthy').length} healthy`} />
      <Metric label="Minimum drift sample" value="30" detail="Production records" />
    </div>
    <div className="overview-grid">
      <Panel title="Dependency health" subtitle="Live infrastructure status">
        {health ? <div className="health-grid">{Object.entries(health.checks).map(([name, check]) => <div className="health-item" key={name}><Status value={check.status} /><strong>{name}</strong><span>{check.message || 'Connected'}</span></div>)}</div> : <EmptyLoading />}
      </Panel>
      <Panel title="Recent datasets" subtitle="Latest uploaded tabular data">
        {datasets.length ? <div className="compact-list">{datasets.slice(0, 5).map(d => <div className="compact-row" key={d.id}><div className="filebadge">CSV</div><div><strong>{d.name}</strong><span>{d.row_count?.toLocaleString()} rows · {d.column_count} columns</span></div><span>{formatDate(d.created_at)}</span></div>)}</div> : <Empty text="No datasets uploaded" />}
      </Panel>
    </div>
  </>
}

function Metric({ label, value, detail, tone }) {
  return <div className="metric"><p>{label}</p><strong className={tone || ''}>{value}</strong><span>{detail}</span></div>
}

function Datasets({ notify }) {
  const [datasets, setDatasets] = useState([])
  const [file, setFile] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [selected, setSelected] = useState(null)
  const [analysis, setAnalysis] = useState(null)
  const [target, setTarget] = useState('')
  const [cleaning, setCleaning] = useState(false)
  const selectedTarget = analysis?.target_details?.find(
    item => item.column_name === target
  )

  async function load() { try { setDatasets((await api('/api/v1/datasets')).datasets || []) } catch (e) { notify(e.message, 'error') } }
  useEffect(() => { void load() }, [])

  async function upload(e) {
    e.preventDefault(); if (!file) return
    setUploading(true)
    const body = new FormData(); body.append('file', file)
    try {
      const result = await api('/api/v1/datasets/upload', { method: 'POST', body })
      notify(`Uploaded ${result.file_name}`); setFile(null); await load(); setSelected(result)
    } catch (e) { notify(e.message, 'error') } finally { setUploading(false) }
  }

  async function analyze(dataset) {
    setSelected(dataset)
    setAnalysis(null)
    setTarget('')
    try { const result = await api(`/api/v1/analysis/${dataset.id}`, { method: 'POST' }); setAnalysis(result.report); notify('Dataset analysis completed') }
    catch (e) { notify(e.message, 'error') }
  }

  async function selectTarget() {
    if (!selected || !selectedTarget) return
    try {
      await api(`/api/v1/datasets/${selected.id}/target-selection`, { method: 'POST', body: JSON.stringify({ target_column: target, problem_type: selectedTarget.problem_type }) })
      notify('Target selected successfully')
    } catch (e) { notify(e.message, 'error') }
  }

  async function cleanupSelectedDataset() {
    if (!selected || cleaning) return
    const confirmed = window.confirm(
      `Permanently remove "${selected.name}", its analyses and training history, ` +
      'MLflow models and artifacts, and related deployments? This cannot be undone.',
    )
    if (!confirmed) return

    setCleaning(true)
    try {
      const result = await api(
        `/api/v1/datasets/${selected.id}/cleanup`,
        { method: 'POST' },
      )
      setSelected(null)
      setAnalysis(null)
      setTarget('')
      await load()
      notify(
        `Cleanup complete: removed ${result.deleted.dataset} dataset, ` +
        `${result.deleted.mlflow_models} model(s), and ` +
        `${result.deleted.deployments} deployment(s).`,
      )
    } catch (e) {
      notify(e.message, 'error')
    } finally {
      setCleaning(false)
    }
  }

  return <>
    <Panel title="Upload dataset" subtitle="CSV, XLSX, or XLS">
      <form className="upload" onSubmit={upload}><label><Icon name="upload" /><strong>{file ? file.name : 'Choose a dataset'}</strong><span>{file ? bytes(file.size) : 'Maximum in-memory upload supported'}</span><input type="file" accept=".csv,.xlsx,.xls" onChange={e => setFile(e.target.files[0])} /></label><button className="primary" disabled={!file || uploading}>{uploading ? 'Uploading…' : 'Upload dataset'}</button></form>
    </Panel>
    <div className="split">
      <Panel title="Datasets" subtitle={`${datasets.length} registered`}> 
        {datasets.length ? <div className="table"><div className="tr th"><span>Name</span><span>Shape</span><span>Size</span><span>Added</span></div>{datasets.map(d => <button className={`tr ${selected?.id === d.id ? 'selected' : ''}`} key={d.id} onClick={() => { setSelected(d); setAnalysis(null); setTarget('') }}><strong>{d.name}</strong><span>{d.row_count} × {d.column_count}</span><span>{bytes(d.size_bytes)}</span><span>{formatDate(d.created_at)}</span></button>)}</div> : <Empty text="Upload your first dataset" />}
      </Panel>
      <Panel title="Dataset workflow" subtitle="Profile and select a target">
        {selected ? <div className="workflow"><div className="workflow-name"><div className="filebadge">{selected.file_type?.toUpperCase()}</div><strong>{selected.name}</strong></div><button onClick={() => analyze(selected)}>Run analysis</button>{analysis?.target_details && <><label>Target column<select value={target} onChange={e => setTarget(e.target.value)}><option value="">Select a target</option>{analysis.target_details.map(t => <option key={t.column_name} value={t.column_name}>{t.column_name}</option>)}</select></label>{selectedTarget && <label>Problem type<input value={selectedTarget.problem_type.replaceAll('_', ' ')} readOnly /></label>}<button className="primary" disabled={!selectedTarget} onClick={selectTarget}>Select target</button>{analysis.data_quality && <div className="quality"><div><span>Rows</span><strong>{analysis.data_quality.row_count}</strong></div><div><span>Duplicates</span><strong>{analysis.data_quality.duplicate_rows}</strong></div><div><span>Missing</span><strong>{analysis.data_quality.total_missing_values}</strong></div></div>}</>}<div className="cleanup-action"><p>Removes the uploaded file, training history, MLflow models, and related deployments.</p><button className="danger" disabled={cleaning} onClick={cleanupSelectedDataset}>{cleaning ? 'Cleaning…' : 'Clean dataset and models'}</button></div></div> : <Empty text="Select a dataset" />}
      </Panel>
    </div>
  </>
}

function Training({ notify }) {
  const [datasets, setDatasets] = useState([])
  const [datasetId, setDatasetId] = useState('')
  const [plan, setPlan] = useState(null)
  const [featureSelectionConfig, setFeatureSelectionConfig] = useState({
    enable_feature_selection: true,
    missing_threshold: 0.5,
    correlation_threshold: 0.95,
    enable_identifier_detection: true,
    enable_duplicate_detection: true,
    enable_constant_detection: true,
    enable_model_based_selection: false,
    feature_selection_mode: 'automatic',
  })
  const [featureChoices, setFeatureChoices] = useState([])
  const [featuresApproved, setFeaturesApproved] = useState(false)
  const [runs, setRuns] = useState([])
  const [candidates, setCandidates] = useState([])
  const [running, setRunning] = useState(false)
  const [trainingJob, setTrainingJob] = useState(null)
  const trainingSocket = useRef(null)
  const [release, setRelease] = useState(null)
  const [requestedBy, setRequestedBy] = useState('')
  const [reviewedBy, setReviewedBy] = useState('')

  useEffect(() => { api('/api/v1/datasets').then(d => setDatasets(d.datasets || [])).catch(e => notify(e.message, 'error')) }, [])
  useEffect(() => () => {
    trainingSocket.current?.close()
    trainingSocket.current = null
  }, [])

  async function loadRuns(id) {
    setDatasetId(id); setRuns([]); setCandidates([]); setPlan(null); setRelease(null); setFeatureChoices([]); setFeaturesApproved(false)
    setTrainingJob(null)
    if (!id) return
    try {
      const result = await api(`/api/v1/datasets/${id}/training-runs`); setRuns(result.training_runs || [])
    } catch (e) { notify(e.message, 'error') }
  }

  async function generatePlan() {
    try {
      const response = await api(`/api/v1/datasets/${datasetId}/training-plan`, {
        method: 'POST',
        body: JSON.stringify(featureSelectionConfig),
      })
      setPlan(response.training_plan)
      const featureReport = response.training_plan.feature_selection
      setFeatureChoices(
        featureReport?.selected_features?.length
          ? featureReport.selected_features
          : featureReport?.recommended_features || [],
      )
      setFeaturesApproved(false)
      notify('Training plan generated')
    } catch (e) { notify(e.message, 'error') }
  }

  async function train() {
    setRunning(true)
    setTrainingJob({
      status: 'queued',
      message: 'Submitting training job…',
    })
    try {
      const selectable = plan?.feature_selection?.selectable_features || []
      const excluded = featureSelectionConfig.feature_selection_mode === 'automatic'
        ? []
        : selectable.filter(feature => !featureChoices.includes(feature))
      const request = {
        ...featureSelectionConfig,
        excluded_features: excluded,
      }
      if (featureSelectionConfig.feature_selection_mode === 'manual') {
        request.included_features = featureChoices
      } else if (featureSelectionConfig.feature_selection_mode === 'approval_based') {
        request.approved_features = featureChoices
      }
      const result = await api(`/api/v1/datasets/${datasetId}/training-jobs`, {
        method: 'POST',
        body: JSON.stringify(request),
      })
      setTrainingJob(result)

      let terminal = false
      let retryTimer
      const finish = async update => {
        setTrainingJob(update)
        if (update.status !== 'completed' && update.status !== 'failed') return
        terminal = true
        setRunning(false)
        clearTimeout(retryTimer)
        trainingSocket.current?.close()
        if (update.status === 'completed') {
          notify(`Model training completed: ${update.best_algorithm}`)
          try {
            const history = await api(`/api/v1/datasets/${datasetId}/training-runs`)
            setRuns(history.training_runs || [])
          } catch (error) {
            notify(`Training completed, but run history could not be refreshed: ${error.message}`, 'error')
          }
        } else {
          notify(update.message || 'Model training failed.', 'error')
        }
      }
      const pollStatus = async () => {
        if (terminal) return
        try {
          await finish(await api(`/api/v1/training-jobs/${result.job_id}`))
        } catch (error) {
          setTrainingJob(current => ({
            ...current,
            message: `Live updates disconnected; reconnecting… (${error.message})`,
          }))
        }
        if (!terminal) retryTimer = setTimeout(pollStatus, 2500)
      }
      const token = sessionStorage.getItem('automlops_token')
      const socketScheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(
        `${socketScheme}//${window.location.host}${result.websocket_path}`,
        ['automlops.v1', `token.${token || ''}`],
      )
      trainingSocket.current = socket
      socket.onmessage = event => {
        try {
          finish(JSON.parse(event.data))
        } catch {
          setTrainingJob(current => ({
            ...current,
            message: 'Received an invalid training status update.',
          }))
        }
      }
      socket.onerror = () => {
        if (!terminal) {
          setTrainingJob(current => ({
            ...current,
            message: 'Live updates disconnected; checking training status…',
          }))
        }
      }
      socket.onclose = () => {
        if (!terminal && trainingSocket.current === socket) {
          retryTimer = setTimeout(pollStatus, 1000)
        }
      }
    } catch (e) {
      setTrainingJob({ status: 'failed', message: e.message })
      notify(e.message, 'error')
      setRunning(false)
    }
  }

  function updateFeatureSelectionConfig(key, value) {
    setFeatureSelectionConfig(current => ({ ...current, [key]: value }))
    setPlan(null)
    setFeatureChoices([])
    setFeaturesApproved(false)
  }

  function toggleFeature(feature) {
    setFeatureChoices(current => (
      current.includes(feature)
        ? current.filter(item => item !== feature)
        : [...current, feature]
    ))
    setFeaturesApproved(false)
  }

  async function openCandidates(run) {
    try {
      const results = (await api(`/api/v1/training-runs/${run.training_run_id}/candidates`)).candidates || []
      setCandidates(results)
      const pendingCandidate = results.find(candidate => {
        const saved = sessionStorage.getItem(`automlops_release_${candidate.candidate_id}`)
        return saved && candidate.approval_status === 'approved'
      })
      if (pendingCandidate) {
        const saved = JSON.parse(sessionStorage.getItem(`automlops_release_${pendingCandidate.candidate_id}`))
        setRelease({ candidateId: pendingCandidate.candidate_id, approvalId: saved.approvalId })
      } else {
        setRelease(null)
      }
    } catch (e) { notify(e.message, 'error') }
  }

  async function approve(candidate, decision) {
    try { await api(`/api/v1/model-candidates/${candidate.candidate_id}/approval`, { method: 'POST', body: JSON.stringify({ decision, reviewed_by: 'console-user', comments: `Decision from AutoMLOps console` }) }); notify(`Candidate ${decision}`); setCandidates(candidates.map(c => c.candidate_id === candidate.candidate_id ? { ...c, approval_status: decision } : c)) } catch (e) { notify(e.message, 'error') }
  }

  async function requestRelease(candidate) {
    if (!requestedBy.trim()) {
      notify('Enter who is requesting the production release.', 'error')
      return
    }

    try {
      const result = await api('/api/v1/model-releases/request', {
        method: 'POST',
        body: JSON.stringify({
          candidate_id: candidate.candidate_id,
          requested_by: requestedBy.trim(),
          comments: 'Production release requested from the AutoMLOps console',
        }),
      })
      setRelease({
        candidateId: candidate.candidate_id,
        approvalId: result.approval_id,
      })
      sessionStorage.setItem(
        `automlops_release_${candidate.candidate_id}`,
        JSON.stringify({ approvalId: result.approval_id }),
      )
      notify('Production release requested. A release decision is required.')
    } catch (e) {
      notify(e.message, 'error')
    }
  }

  async function decideRelease(decision) {
    if (!release || !reviewedBy.trim()) {
      notify('Enter who is reviewing the production release.', 'error')
      return
    }

    try {
      const result = await api(
        `/api/v1/model-releases/${release.approvalId}/decision`,
        {
          method: 'POST',
          body: JSON.stringify({
            decision,
            reviewed_by: reviewedBy.trim(),
            comments: `Production release ${decision} from the AutoMLOps console`,
          }),
        },
      )
      setRelease({ ...release, decision })
      sessionStorage.removeItem(`automlops_release_${release.candidateId}`)
      notify(
        decision === 'approved' && result.registered_model
          ? 'Production release approved and model registered. Refresh Registry to view it.'
          : `Production release ${decision}.`,
      )
    } catch (e) {
      notify(e.message, 'error')
    }
  }

  const selectableFeatures = plan?.feature_selection?.selectable_features || []
  const displayedFeatureCount = featureSelectionConfig.feature_selection_mode === 'automatic'
    ? plan?.feature_selection?.selected_feature_count ?? 0
    : featureChoices.length
  const canTrain = Boolean(
    datasetId
    && plan
    && !running
    && (
      featureSelectionConfig.feature_selection_mode === 'automatic'
      || (
        featureChoices.length > 0
        && (
          featureSelectionConfig.feature_selection_mode !== 'approval_based'
          || featuresApproved
        )
      )
    ),
  )

  return <>
    <Panel title="Training control" subtitle="Review feature selection before training" action={<div className="inline-actions"><select value={datasetId} disabled={running} onChange={e => loadRuns(e.target.value)}><option value="">Select dataset</option>{datasets.map(d => <option value={d.id} key={d.id}>{d.name}</option>)}</select><button disabled={!datasetId || running} onClick={generatePlan}>Analyze features</button><button className="primary" disabled={!canTrain} onClick={train}>{running ? 'Training…' : 'Start training'}</button></div>}>
      {trainingJob && <div className={`training-job ${trainingJob.status}`}>
        <Status value={trainingJob.status} />
        <div><strong>{trainingJob.status === 'completed' ? 'Training finished' : trainingJob.status === 'failed' ? 'Training failed' : 'Training in progress'}</strong>
          <p>{trainingJob.message}</p>
        </div>
      </div>}
      <div className="feature-config">
        <label>Selection mode
          <select value={featureSelectionConfig.feature_selection_mode} onChange={event => updateFeatureSelectionConfig('feature_selection_mode', event.target.value)}>
            <option value="automatic">Automatic</option>
            <option value="approval_based">Approval based</option>
            <option value="manual">Manual</option>
          </select>
        </label>
        <label>Maximum missing fraction
          <input type="number" min="0" max="1" step="0.05" value={featureSelectionConfig.missing_threshold} onChange={event => updateFeatureSelectionConfig('missing_threshold', Number(event.target.value))} />
        </label>
        <label>Correlation warning threshold
          <input type="number" min="0" max="1" step="0.05" value={featureSelectionConfig.correlation_threshold} onChange={event => updateFeatureSelectionConfig('correlation_threshold', Number(event.target.value))} />
        </label>
        {[
          ['enable_feature_selection', 'Enable automatic feature analysis'],
          ['enable_identifier_detection', 'Detect likely identifiers'],
          ['enable_duplicate_detection', 'Detect duplicate columns'],
          ['enable_constant_detection', 'Detect constant features'],
          ['enable_model_based_selection', 'Calculate held-out permutation importance'],
        ].map(([key, label]) => <label className="feature-config-check" key={key}>
          <input type="checkbox" checked={featureSelectionConfig[key]} onChange={event => updateFeatureSelectionConfig(key, event.target.checked)} />
          {label}
        </label>)}
      </div>
      {plan ? <>
        <div className="plan"><div><span>Selected features</span><strong>{displayedFeatureCount}</strong></div><div><span>Excluded features</span><strong>{plan.feature_selection?.excluded_feature_count ?? 0}</strong></div><div><span>Algorithms</span><strong>{plan.algorithms?.length || 0}</strong></div><div><span>CV folds</span><strong>{plan.cv_folds}</strong></div></div>
        <section className="feature-review">
          <h3>Feature selection report</h3>
          <p>Target: {plan.target_column} · Strategy: {plan.feature_selection?.strategy} · Mode: {plan.feature_selection?.mode}</p>
          {featureSelectionConfig.feature_selection_mode !== 'automatic' && <div className="feature-check-list">
            {selectableFeatures.map(feature => <label key={feature}>
              <input type="checkbox" checked={featureChoices.includes(feature)} onChange={() => toggleFeature(feature)} />
              {feature}
            </label>)}
          </div>}
          {featureSelectionConfig.feature_selection_mode === 'approval_based' && <label className="feature-approval">
            <input type="checkbox" checked={featuresApproved} onChange={event => setFeaturesApproved(event.target.checked)} />
            I approve this selected feature list for training
          </label>}
          {!!plan.feature_selection?.excluded_features?.length && <details>
            <summary>Excluded features and reasons ({plan.feature_selection.excluded_features.length})</summary>
            <ul>{plan.feature_selection.excluded_features.map(item => <li key={`${item.feature}-${item.reason}`}><strong>{item.feature}</strong>: {item.reason}</li>)}</ul>
          </details>}
          {!!plan.feature_selection?.warnings?.length && <ul className="feature-warnings">{plan.feature_selection.warnings.map(warning => <li key={warning}>{warning}</li>)}</ul>}
        </section>
      </> : <Empty text="Select a dataset, configure feature selection, and analyze features" />}
    </Panel>
    <div className="split"><Panel title="Training runs" subtitle="Execution history">{runs.length ? <div className="table"><div className="tr th"><span>Algorithm</span><span>Status</span><span>Rows</span><span>Opened</span></div>{runs.map(r => <button className="tr" key={r.training_run_id} onClick={() => { openCandidates(r); setRelease(null) }}><strong>{r.best_algorithm || 'Pending'}</strong><Status value={r.status} /><span>{r.training_rows}</span><span>{formatDate(r.created_at)}</span></button>)}</div> : <Empty text="No training runs" />}</Panel><Panel title="Candidates" subtitle="Review candidates and request production releases">{candidates.some(c => c.approval_status === 'approved') && <div className="release-fields"><label>Requested by<input value={requestedBy} onChange={e => setRequestedBy(e.target.value)} placeholder="Your name" /></label><label>Release reviewer<input value={reviewedBy} onChange={e => setReviewedBy(e.target.value)} placeholder="Reviewer name" /></label><p>Candidate approval and production release approval are separate steps.</p></div>}{candidates.length ? <div className="candidate-list">{candidates.map(c => <div className="candidate" key={c.candidate_id}><div><strong>{c.algorithm}</strong><span>Rank #{c.rank} · {c.cv_metric}: {Number(c.cv_score_mean).toFixed(4)}</span></div><Status value={c.approval_status} /><div className="candidate-actions"><button disabled={c.approval_status !== 'pending'} onClick={() => approve(c, 'approved')}>Approve</button><button disabled={c.approval_status !== 'pending'} onClick={() => approve(c, 'rejected')}>Reject</button>{c.approval_status === 'approved' && (!release || release.candidateId !== c.candidate_id) && <button className="primary" onClick={() => requestRelease(c)}>Request release</button>}{release?.candidateId === c.candidate_id && (release.decision ? <Status value={`release ${release.decision}`} /> : <><button className="primary" onClick={() => decideRelease('approved')}>Approve release</button><button onClick={() => decideRelease('rejected')}>Reject release</button></>)}</div></div>)}</div> : <Empty text="Select a training run" />}</Panel></div>
  </>
}

function Registry({ notify }) {
  const [models, setModels] = useState([])
  async function load() { try { setModels((await api('/api/v1/model-registry')).models || []) } catch (e) { notify(e.message, 'error') } }
  useEffect(() => { void load() }, [])
  return <Panel title="Registered models" subtitle="Approved application registry records" action={<button onClick={load}>Refresh</button>}><div className="table"><div className="tr th registry"><span>Model</span><span>Algorithm</span><span>Version</span><span>Stage</span><span>Registered</span></div>{models.map(m => <div className="tr registry" key={m.registry_id}><strong>{m.model_name}</strong><span>{m.algorithm}</span><span>v{m.version}</span><Status value={m.stage} /><span>{formatDate(m.created_at)}</span></div>)}</div>{!models.length && <Empty text="No registered models" />}</Panel>
}

function Deployments({ notify }) {
  const [deployments, setDeployments] = useState([])
  const [registry, setRegistry] = useState([])
  const [form, setForm] = useState({ registry_id: '', deployment_name: '', environment: 'development', host_port: 8002 })
  async function load() { try { const [d, r] = await Promise.all([api('/api/v1/deployments'), api('/api/v1/model-registry')]); setDeployments(d.deployments || []); setRegistry(r.models || []) } catch (e) { notify(e.message, 'error') } }
  useEffect(() => { void load() }, [])
  async function create() { try { await api('/api/v1/deployments', { method: 'POST', body: JSON.stringify(form) }); notify('Deployment record created'); await load() } catch (e) { notify(e.message, 'error') } }
  async function health(id) { try { await api(`/api/v1/deployments/${id}/health`, { method: 'POST' }); notify('Health check completed'); await load() } catch (e) { notify(e.message, 'error') } }
  async function operate(id, action) {
    try {
      await api(`/api/v1/deployments/${id}/${action}`, { method: 'POST' })
      notify(`Deployment ${action} completed`)
      await load()
    } catch (e) { notify(e.message, 'error') }
  }
  async function refreshStatus(id) {
    try {
      await api(`/api/v1/deployments/${id}/status`)
      await load()
    } catch (e) { notify(e.message, 'error'); await load() }
  }
  return <><Panel title="Create deployment" subtitle="Each deployment gets an isolated serving container"><div className="deployment-form"><select value={form.registry_id} onChange={e => setForm({ ...form, registry_id: e.target.value })}><option value="">Select registered model</option>{registry.map(m => <option value={m.registry_id} key={m.registry_id}>{m.model_name} · v{m.version}</option>)}</select><input value={form.deployment_name} onChange={e => setForm({ ...form, deployment_name: e.target.value })} placeholder="Deployment name" /><select value={form.environment} onChange={e => setForm({ ...form, environment: e.target.value })}><option>development</option><option>production</option></select><input type="number" min="1024" max="65535" value={form.host_port} onChange={e => setForm({ ...form, host_port: Number(e.target.value) })} /><button className="primary" onClick={create}>Create deployment</button></div><p className="field-hint">Port 8001 remains reserved for the existing deployment. New deployments default to 8002; each port must be unique and available.</p></Panel><Panel title="Deployments" subtitle="Independent model-serving containers" action={<button onClick={load}>Refresh</button>}><div className="deployment-list">{deployments.map(d => <div className="deployment" key={d.deployment_id}><div className="deployment-main"><div className="rocket">↗</div><div><strong>{d.deployment_name}</strong><span>{d.environment} · port {d.host_port}</span></div></div><Status value={d.status} /><div className="deployment-controls"><button onClick={() => refreshStatus(d.deployment_id)}>Status</button><button onClick={() => health(d.deployment_id)}>Health</button>{d.status === 'stopped' || d.status === 'failed' ? <button onClick={() => operate(d.deployment_id, 'start')}>Start</button> : <button onClick={() => operate(d.deployment_id, 'stop')}>Stop</button>}<button onClick={() => operate(d.deployment_id, 'restart')}>Restart</button></div></div>)}</div>{!deployments.length && <Empty text="No deployments" />}</Panel></>
}

function Monitoring({ notify }) {
  const [deployments, setDeployments] = useState([])
  const [deploymentId, setDeploymentId] = useState('')
  const [monitoring, setMonitoring] = useState(null)
  const [history, setHistory] = useState([])
  useEffect(() => { api('/api/v1/deployments').then(d => setDeployments(d.deployments || [])).catch(e => notify(e.message, 'error')) }, [])
  async function load(id) {
    setDeploymentId(id)
    if (!id) return
    try {
      const [m, h] = await Promise.all([api(`/api/v1/deployments/${id}/monitoring`), api(`/api/v1/deployments/${id}/drift-history`)])
      setMonitoring(m.monitoring); setHistory(h.drift_reports || [])
    } catch (e) { notify(e.message, 'error') }
  }
  return <><Panel title="Deployment monitoring" action={<select value={deploymentId} onChange={e => load(e.target.value)}><option value="">Select deployment</option>{deployments.map(d => <option value={d.deployment_id} key={d.deployment_id}>{d.deployment_name}</option>)}</select>}>
    {monitoring ? <div className="metric-grid monitoring"><Metric label="Requests" value={monitoring.request_count} detail="Total predictions" /><Metric label="Success rate" value={`${monitoring.success_rate_percentage}%`} detail={`${monitoring.success_count} successful`} /><Metric label="Failure count" value={monitoring.failure_count} detail="Prediction failures" /><Metric label="Average latency" value={`${Number(monitoring.avg_latency_ms).toFixed(1)} ms`} detail="Mean request latency" /></div> : <Empty text="Select a deployment" />}
  </Panel><Panel title="Drift history" subtitle="Population Stability Index reports"><div className="table"><div className="tr th drift"><span>Status</span><span>Average PSI</span><span>Production rows</span><span>Observed</span></div>{history.map(r => <div className="tr drift" key={r.id}><Status value={r.status} /><strong>{Number(r.average_psi).toFixed(4)}</strong><span>{r.production_rows}</span><span>{formatDate(r.created_at)}</span></div>)}</div>{!history.length && <Empty text="No drift reports" />}</Panel></>
}

function PredictionConsole({ notify }) {
  const [deployments, setDeployments] = useState([])
  const [deploymentId, setDeploymentId] = useState('')
  const [recordsText, setRecordsText] = useState('')
  const [csvFile, setCsvFile] = useState(null)
  const csvInput = useRef(null)
  const [result, setResult] = useState(null)
  const [sending, setSending] = useState(false)
  const [csvSending, setCsvSending] = useState(false)

  useEffect(() => {
    api('/api/v1/deployments')
      .then(data => {
        const healthyDeployments = (data.deployments || []).filter(item => item.status === 'healthy')
        setDeployments(healthyDeployments)
        if (healthyDeployments.length === 1) setDeploymentId(healthyDeployments[0].deployment_id)
      })
      .catch(error => notify(error.message, 'error'))
  }, [])

  async function submitPrediction(event) {
    event.preventDefault()
    let records
    try {
      records = JSON.parse(recordsText)
    } catch {
      notify('Enter valid JSON for the records array.', 'error')
      return
    }

    if (!Array.isArray(records) || records.length === 0 || records.some(record => (
      record === null || typeof record !== 'object' || Array.isArray(record)
    ))) {
      notify('Records must be a non-empty JSON array of objects.', 'error')
      return
    }

    setSending(true)
    setResult(null)
    try {
      const response = await api(`/api/v1/deployments/${deploymentId}/predict`, {
        method: 'POST',
        body: JSON.stringify({ records }),
      })
      setResult(response)
      notify(`${response.prediction_result?.prediction_count ?? records.length} prediction(s) completed.`)
    } catch (error) {
      notify(error.message, 'error')
    } finally {
      setSending(false)
    }
  }

  async function submitCsvPrediction(event) {
    event.preventDefault()
    if (!csvFile || !deploymentId) return

    setCsvSending(true)
    try {
      const formData = new FormData()
      formData.append('file', csvFile)
      await downloadFile(
        `/api/v1/deployments/${deploymentId}/predict/csv`,
        formData,
        'predictions.csv',
      )
      setCsvFile(null)
      if (csvInput.current) csvInput.current.value = ''
      notify('CSV predictions downloaded.')
    } catch (error) {
      notify(error.message, 'error')
    } finally {
      setCsvSending(false)
    }
  }

  return <>
    <Panel title="Run prediction" subtitle="Send one or more records to a healthy serving deployment">
      {deployments.length ? <form className="prediction-form" onSubmit={submitPrediction}>
        <label>Healthy deployment
          <select value={deploymentId} onChange={event => setDeploymentId(event.target.value)} required>
            <option value="">Select deployment</option>
            {deployments.map(deployment => <option value={deployment.deployment_id} key={deployment.deployment_id}>{deployment.deployment_name}</option>)}
          </select>
        </label>
        <label>Records (JSON array)
          <textarea
            value={recordsText}
            onChange={event => setRecordsText(event.target.value)}
            placeholder={'[\n  {"feature_a": 1.2, "feature_b": "blue"}\n]'}
            rows={10}
            spellCheck="false"
            required
          />
          <span className="field-hint">Use the exact feature names and value types expected by the selected model. Do not include the target column.</span>
        </label>
        <div className="prediction-notice"><strong>Monitoring impact</strong><span>Every prediction updates request metrics. Batches with 30 or more records also run drift detection and may add a drift-history report.</span></div>
        <button className="primary" type="submit" disabled={!deploymentId || !recordsText.trim() || sending}>{sending ? 'Predicting…' : 'Run prediction'}</button>
      </form> : <Empty text="No healthy deployments are available. Create a deployment record and check its health first." />}
    </Panel>
    {deployments.length > 0 && <Panel title="Predict from CSV" subtitle="Upload a feature CSV and download a copy with predictions">
      <form className="prediction-form csv-prediction-form" onSubmit={submitCsvPrediction}>
        <label htmlFor="prediction-csv">CSV file</label>
        <input
          ref={csvInput}
          id="prediction-csv"
          className="prediction-csv-input"
          type="file"
          accept=".csv,text/csv"
          onChange={event => setCsvFile(event.target.files?.[0] || null)}
          required
        />
        <span className="field-hint">Use the selected healthy deployment. Keep the model’s feature columns and types; do not include the target or an existing prediction column. Maximum file size: 100 MiB.</span>
        <button className="primary" type="submit" disabled={!deploymentId || !csvFile || csvSending}>{csvSending ? 'Predicting CSV…' : 'Predict and download CSV'}</button>
      </form>
    </Panel>}
    {result && <Panel title="Prediction result" subtitle={`${result.prediction_result?.prediction_count ?? 0} record(s)`}>
      <pre className="prediction-result">{JSON.stringify(result, null, 2)}</pre>
    </Panel>}
  </>
}

function Settings({ token, saveToken, notify }) {
  const [value, setValue] = useState(token)
  return <Panel title="API connection" subtitle="Configure admin bearer authentication"><div className="settings-form"><label>API base URL<input value={window.location.origin} readOnly /></label><label>Admin API bearer token<input type="password" value={value} onChange={e => setValue(e.target.value)} placeholder="Paste API_ACCESS_TOKEN" autoComplete="off" /></label><button className="primary" onClick={() => { saveToken(value.trim()); notify('API settings saved') }}>Save settings</button></div></Panel>
}

function Empty({ text }) { return <div className="empty"><span>◫</span><p>{text}</p></div> }
function EmptyLoading() { return <div className="empty"><span>⌁</span><p>Loading status…</p></div> }

createRoot(document.getElementById('root')).render(<App />)
