// SomnaAI Dynamic Multi-Device API Client
const HOSTNAME = window.location.hostname || 'localhost';
const API_BASE_URL = `http://${HOSTNAME}:5000/api`;

let neckApneaChart = null;
let caffeineScreenChart = null;

document.addEventListener('DOMContentLoaded', () => {
    checkBackendHealth();
    fetchDatasetStats();
    submitPrediction();
});

// Tab Switching Logic
function switchTab(tabId, btnEl) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    
    document.getElementById(tabId).classList.add('active');
    btnEl.classList.add('active');
}

// Adjust Neck Circumference default based on gender
function adjustNeckDefault() {
    const gender = document.getElementById('gender').value;
    const neckInput = document.getElementById('neck_circumference');
    if (gender === 'Female' && neckInput.value > 41) {
        neckInput.value = 34.0;
        updateNeckLabel(34.0);
    } else if (gender === 'Male' && neckInput.value < 34) {
        neckInput.value = 39.0;
        updateNeckLabel(39.0);
    }
}

function updateNeckLabel(val) {
    const el = document.getElementById('val_neck_circumference');
    const gender = document.getElementById('gender').value;
    const isHigh = (gender === 'Male' && val >= 43.0) || (gender === 'Female' && val >= 38.0);
    if (el) {
        el.innerText = parseFloat(val).toFixed(1);
        el.style.color = isHigh ? 'var(--accent-rose)' : 'var(--accent-cyan)';
    }
}

function updateHrvLabel(val) {
    const el = document.getElementById('val_hrv');
    if (el) {
        el.innerText = parseFloat(val).toFixed(1);
        el.style.color = val < 35.0 ? 'var(--accent-amber)' : 'var(--accent-emerald)';
    }
}

function updateLabel(id, val) {
    const el = document.getElementById('val_' + id);
    if (el) el.innerText = val;
}

function updateStressLabel(val) {
    const el = document.getElementById('val_stress_level');
    if (el) {
        el.innerText = val;
        if (val <= 3) el.className = 'stress-badge stress-low';
        else if (val <= 6) el.className = 'stress-badge stress-mid';
        else el.className = 'stress-badge stress-high';
    }
}

async function checkBackendHealth() {
    const badge = document.getElementById('apiStatusBadge');
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (response.ok) {
            const data = await response.json();
            badge.className = 'api-status';
            badge.innerHTML = `<span class="status-dot pinging"></span><span class="status-text">Flask 24-Feature API Active</span>`;
        } else throw new Error();
    } catch (err) {
        badge.className = 'api-status offline';
        badge.innerHTML = `<span class="status-dot"></span><span class="status-text">Backend Offline</span>`;
    }
}

async function fetchDatasetStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/stats`);
        if (response.ok) {
            const stats = await response.json();
            renderNeckApneaChart();
            renderCaffeineScreenChart();
        }
    } catch (err) {
        renderNeckApneaChart();
        renderCaffeineScreenChart();
    }
}

// 24-Feature Prediction Request
async function submitPrediction() {
    const btn = document.getElementById('btnPredict');
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing 24 Clinical Features...`;
    btn.disabled = true;

    const reqPayload = {
        // Demographics & Body
        gender: document.getElementById('gender').value,
        age: parseInt(document.getElementById('age').value),
        bmi_category: document.getElementById('bmi_category').value,
        
        // STOP-BANG Airway & Vitals
        neck_circumference: parseFloat(document.getElementById('neck_circumference').value),
        snoring_frequency: document.getElementById('snoring_frequency').value,
        systolic_bp: parseInt(document.getElementById('systolic_bp').value),
        diastolic_bp: parseInt(document.getElementById('diastolic_bp').value),
        hypertension_diagnosis: document.getElementById('hypertension_diagnosis').value,
        heart_rate: parseFloat(document.getElementById('heart_rate').value),
        hrv: parseFloat(document.getElementById('hrv').value),
        
        // Behavioral & Hygiene
        sleep_duration: parseFloat(document.getElementById('sleep_duration').value),
        stress_level: parseInt(document.getElementById('stress_level').value),
        caffeine_intake: parseInt(document.getElementById('caffeine_intake').value),
        screen_time: parseFloat(document.getElementById('screen_time').value),
        physical_activity: parseFloat(document.getElementById('physical_activity').value),
        daily_steps: parseInt(document.getElementById('daily_steps').value),
        alcohol_consumption: document.getElementById('alcohol_consumption').value,
        smoking_status: document.getElementById('smoking_status').value,
        
        // Circadian & Environment
        occupation: document.getElementById('occupation').value,
        work_shift: document.getElementById('work_shift').value,
        sleep_environment: document.getElementById('sleep_environment').value,
        family_history: document.getElementById('family_history').value,
        daytime_naps: document.getElementById('daytime_naps').value,
        caregiver_status: document.getElementById('caregiver_status').value
    };

    document.getElementById('apiReqPayload').innerText = JSON.stringify(reqPayload, null, 2);

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(reqPayload)
        });

        if (!response.ok) throw new Error("API error");

        const data = await response.json();
        document.getElementById('apiResPayload').innerText = JSON.stringify(data, null, 2);
        displayResults(data);

    } catch (err) {
        console.warn("Using client-side fallback inference:", err);
        const fallback = computeFallback(reqPayload);
        document.getElementById('apiResPayload').innerText = JSON.stringify(fallback, null, 2) + "\n\n/* Local Fallback */";
        displayResults(fallback);
    } finally {
        btn.innerHTML = `<i class="fa-solid fa-bolt"></i> Run 24-Feature Clinical Inference`;
        btn.disabled = false;
    }
}

function displayResults(data) {
    const qualityScore = data.predicted_quality;
    const disorder = data.predicted_disorder;
    const probs = data.disorder_probabilities || {};

    // 1. Quality Score Gauge
    document.getElementById('resQualityScore').innerText = qualityScore.toFixed(1);
    const deg = Math.round((qualityScore / 10) * 360);
    const gauge = document.getElementById('gaugeCircle');
    gauge.style.background = `conic-gradient(var(--primary-indigo) 0deg ${deg}deg, rgba(255, 255, 255, 0.08) ${deg}deg 360deg)`;

    const descEl = document.getElementById('resQualityDescription');
    if (qualityScore >= 8.0) {
        descEl.innerText = "Optimal Sleep Architecture";
        descEl.style.color = "var(--accent-emerald)";
    } else if (qualityScore >= 6.0) {
        descEl.innerText = "Moderate Sleep Quality";
        descEl.style.color = "var(--accent-cyan)";
    } else {
        descEl.innerText = "Impaired Sleep Quality";
        descEl.style.color = "var(--accent-rose)";
    }

    // 2. Sleep Disorder Risk Badge
    const badge = document.getElementById('resDisorderBadge');
    if (disorder === 'Insomnia') {
        badge.className = 'disorder-badge badge-insomnia';
        badge.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> Insomnia Risk`;
    } else if (disorder === 'Sleep Apnea') {
        badge.className = 'disorder-badge badge-apnea';
        badge.innerHTML = `<i class="fa-solid fa-lungs-virus"></i> Sleep Apnea Risk`;
    } else {
        badge.className = 'disorder-badge badge-none';
        badge.innerHTML = `<i class="fa-solid fa-circle-check"></i> Low Risk (None)`;
    }

    // Probabilities
    const pNone = probs['None'] !== undefined ? probs['None'] : 85;
    const pInsomnia = probs['Insomnia'] !== undefined ? probs['Insomnia'] : 10;
    const pApnea = probs['Sleep Apnea'] !== undefined ? probs['Sleep Apnea'] : 5;

    document.getElementById('probNoneVal').innerText = pNone + '%';
    document.getElementById('probNoneBar').style.width = pNone + '%';

    document.getElementById('probInsomniaVal').innerText = pInsomnia + '%';
    document.getElementById('probInsomniaBar').style.width = pInsomnia + '%';

    document.getElementById('probApneaVal').innerText = pApnea + '%';
    document.getElementById('probApneaBar').style.width = pApnea + '%';

    // 3. Actionable Recommendations List
    const recsList = document.getElementById('recommendationsList');
    recsList.innerHTML = '';

    if (data.recommendations && data.recommendations.length > 0) {
        data.recommendations.forEach(rec => {
            const div = document.createElement('div');
            div.className = `rec-item ${rec.type}`;
            div.innerHTML = `
                <div class="rec-title">${rec.title}</div>
                <div class="rec-text">${rec.text}</div>
            `;
            recsList.appendChild(div);
        });
    }
}

// Client Fallback Logic
function computeFallback(inputs) {
    let q = 6.0 + (inputs.sleep_duration * 0.35) - (inputs.stress_level * 0.25) - (inputs.caffeine_intake * 0.2) - (inputs.screen_time * 0.25) + (inputs.hrv * 0.025);
    if (inputs.bmi_category === 'Obese') q -= 1.0;
    q = Math.max(1.0, Math.min(10.0, Math.round(q * 10) / 10));

    let disorder = "None";
    let pNone = 80, pIns = 12, pApn = 8;
    
    if (inputs.neck_circumference >= 43 || (inputs.bmi_category === 'Obese' && inputs.snoring_frequency !== 'Never')) {
        disorder = "Sleep Apnea";
        pApn = 82; pNone = 12; pIns = 6;
    } else if (inputs.stress_level >= 7 && inputs.screen_time >= 2.0) {
        disorder = "Insomnia";
        pIns = 75; pNone = 18; pApn = 7;
    }

    return {
        predicted_quality: q,
        predicted_disorder: disorder,
        disorder_probabilities: { "None": pNone, "Insomnia": pIns, "Sleep Apnea": pApn },
        recommendations: [
            { type: "info", title: "STOP-BANG Neck Assessment", text: `Neck circumference (${inputs.neck_circumference} cm) is a clinical marker for airway size.` },
            { type: "warning", title: "Sleep Hygiene Optimization", text: `Caffeine (${inputs.caffeine_intake} cups) and screen time (${inputs.screen_time} hrs) directly alter melatonin latency.` }
        ]
    };
}

// Chart 1: Neck Circumference vs Sleep Apnea Risk
function renderNeckApneaChart() {
    const ctx = document.getElementById('chartNeckApnea').getContext('2d');
    if (neckApneaChart) neckApneaChart.destroy();

    neckApneaChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: ['32cm', '35cm', '38cm', '41cm (Threshold)', '44cm (High Risk)', '47cm+'],
            datasets: [{
                label: 'STOP-BANG Sleep Apnea Clinical Probability (%)',
                data: [4, 8, 18, 45, 78, 92],
                borderColor: '#f43f5e',
                backgroundColor: 'rgba(244, 63, 94, 0.15)',
                borderWidth: 3,
                fill: true,
                tension: 0.4,
                pointBackgroundColor: '#f43f5e',
                pointRadius: 5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: '#9ca3af', font: { family: 'Space Grotesk' } } } },
            scales: {
                x: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });
}

// Chart 2: Caffeine & Screen Time Disruption
function renderCaffeineScreenChart() {
    const ctx = document.getElementById('chartCaffeineScreen').getContext('2d');
    if (caffeineScreenChart) caffeineScreenChart.destroy();

    caffeineScreenChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['0 cups / 0h screen', '1 cup / 1h screen', '2 cups / 2h screen', '3 cups / 3h screen', '4+ cups / 4h+ screen'],
            datasets: [{
                label: 'Predicted Sleep Quality Rating (1-10)',
                data: [8.8, 8.2, 7.1, 5.8, 4.3],
                backgroundColor: ['rgba(16, 185, 129, 0.7)', 'rgba(6, 182, 212, 0.7)', 'rgba(245, 158, 11, 0.7)', 'rgba(244, 63, 94, 0.7)', 'rgba(225, 29, 72, 0.8)'],
                borderColor: ['#10b981', '#06b6d4', '#f59e0b', '#f43f5e', '#e11d48'],
                borderWidth: 1.5,
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { color: '#9ca3af', font: { family: 'Space Grotesk' } } } },
            scales: {
                x: { ticks: { color: '#9ca3af' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { ticks: { color: '#9ca3af', min: 0, max: 10 }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });
}