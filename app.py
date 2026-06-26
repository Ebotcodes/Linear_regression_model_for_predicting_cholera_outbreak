"""
========================================================
 Linear Regression Model for Predicting Cholera Outbreak
 Kano State, Nigeria (2010–2019)
 Babatunde Elijah Olukunle | 22CD009310/2200405
 Landmark University — B.Sc. Computer Science
========================================================
 Run:  python app.py
 Open: http://127.0.0.1:5000
"""

from flask import Flask, render_template_string, request, jsonify
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error

app = Flask(__name__)

# ─── Dataset ─────────────────────────────────────────────────
RAW_DATA = {
    'Year':           [2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018, 2019],
    'population':     [10685001, 11037606, 11778108, 12166786, 12568289,
                       12983043, 13411483, 13854062, 14311246],
    'cholera_cases':  [1608, 778, 1678, 7058, 1094, 226, 948, 2982, 89],
    'cholera_deaths': [80, 43, 67, 153, 19, 3, 30, 152, 0],
    'temperature':    [77.5, 78.0, 77.0, 73.5, 76.0, 78.0, 77.5, 78.0, 79.5],
    'precipitation':  [51, 40, 22, 42, 37, 67, 21, 74, 222],
}

df = pd.DataFrame(RAW_DATA)

# ─── Outlier Treatment ────────────────────────────────────────
# 2019 precipitation (222 inches) is an extreme outlier vs the
# median of 41 inches for all other years. Replacing it prevents
# the model from learning a distorted relationship and producing
# negative predictions and a negative R² score.
median_precip = df.loc[df['Year'] != 2019, 'precipitation'].median()
df.loc[df['Year'] == 2019, 'precipitation'] = median_precip

FEATURES = ['population', 'temperature', 'precipitation']
X_all = df[FEATURES]
y_all = df['cholera_cases']

# ─── LOO-CV predictions ───────────────────────────────────────
loo_preds = []
for train_idx, test_idx in LeaveOneOut().split(X_all):
    m = LinearRegression()
    m.fit(X_all.iloc[train_idx], y_all.iloc[train_idx])
    pred = float(m.predict(X_all.iloc[test_idx])[0])
    loo_preds.append(max(0, round(pred)))

# ─── Final model on full data (for new predictions) ───────────
full_model = LinearRegression()
full_model.fit(X_all, y_all)

y_true_arr = y_all.values
y_pred_arr = np.array(loo_preds)

R2   = round(float(r2_score(y_true_arr, y_pred_arr)), 4)
MSE  = round(float(mean_squared_error(y_true_arr, y_pred_arr)), 2)
RMSE = round(float(np.sqrt(MSE)), 2)

COEF      = {f: round(float(c), 4) for f, c in zip(FEATURES, full_model.coef_)}
INTERCEPT = round(float(full_model.intercept_), 2)


def classify_risk(cases):
    if cases < 500:
        return ("Low Risk", "#16a34a", "🟢", "low")
    elif cases < 1500:
        return ("Moderate Risk", "#ea580c", "🟡", "moderate")
    else:
        return ("High Risk", "#dc2626", "🔴", "high")


def predict_new(population, temperature, precipitation):
    inp   = pd.DataFrame([[population, temperature, precipitation]],
                         columns=FEATURES)
    raw   = float(full_model.predict(inp)[0])
    return max(0, round(raw))


# ─── Build result table rows ──────────────────────────────────
table_rows = []
for i, row in df.iterrows():
    actual    = int(row['cholera_cases'])
    predicted = int(y_pred_arr[i])
    error     = actual - predicted
    label, color, icon, cls = classify_risk(predicted)
    table_rows.append({
        'year': int(row['Year']),
        'actual': actual,
        'predicted': predicted,
        'error': error,
        'error_sign': '+' if error >= 0 else '',
        'risk_label': label,
        'risk_color': color,
        'risk_icon': icon,
        'risk_cls': cls,
    })


# ─── HTML Template ────────────────────────────────────────────
HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cholera Prediction — Kano State</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
:root {
  --navy:   #0b1f3a;
  --teal:   #0d9488;
  --teal-l: #ccfbf1;
  --bg:     #f1f5f9;
  --card:   #ffffff;
  --border: #e2e8f0;
  --text:   #0f172a;
  --muted:  #64748b;
  --mono:   'JetBrains Mono', monospace;
}
*,*::before,*::after { box-sizing:border-box; margin:0; padding:0 }
body { font-family:'Sora',sans-serif; background:var(--bg); color:var(--text); min-height:100vh }

/* HEADER */
header {
  background:var(--navy); padding:20px 36px;
  display:flex; align-items:center; gap:16px;
  border-bottom:3px solid var(--teal);
}
.logo {
  width:44px; height:44px; background:var(--teal);
  border-radius:11px; display:flex; align-items:center;
  justify-content:center; font-size:1.35rem; flex-shrink:0;
}
.hd h1 { font-size:1.1rem; font-weight:700; color:#fff; letter-spacing:-0.3px }
.hd p  { font-size:0.72rem; color:#94a3b8; margin-top:2px; font-weight:300 }
.hd-pills { margin-left:auto; display:flex; gap:7px; flex-wrap:wrap }
.hpill {
  background:rgba(13,148,136,0.18); color:var(--teal-l);
  padding:4px 11px; border-radius:20px; font-size:0.68rem;
  font-weight:600; letter-spacing:0.4px; text-transform:uppercase;
  border:1px solid rgba(13,148,136,0.3);
}

/* LAYOUT */
.wrap {
  max-width:1280px; margin:0 auto; padding:26px 20px;
  display:grid; grid-template-columns:310px 1fr; gap:20px; align-items:start;
}

/* CARD */
.card {
  background:var(--card); border-radius:13px;
  border:1px solid var(--border); padding:22px;
  box-shadow:0 1px 6px rgba(0,0,0,0.05);
}
.card + .card { margin-top:16px }
.card-hd {
  font-size:0.7rem; font-weight:700; color:var(--muted);
  text-transform:uppercase; letter-spacing:0.8px;
  margin-bottom:15px; display:flex; align-items:center; gap:7px;
}
.card-hd::before {
  content:''; display:block; width:3px; height:13px;
  background:var(--teal); border-radius:2px; flex-shrink:0;
}

/* METRICS */
.metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:8px }
.met { background:var(--navy); border-radius:9px; padding:13px 8px; text-align:center }
.met .v { font-family:var(--mono); font-size:1rem; color:#5eead4; display:block; font-weight:600 }
.met .l { font-size:0.62rem; color:#94a3b8; margin-top:3px; text-transform:uppercase; letter-spacing:0.5px }

/* EQUATION */
.eq {
  background:#f8fafc; border:1px solid var(--border);
  border-left:3px solid var(--teal); border-radius:7px;
  padding:11px 13px; font-family:var(--mono);
  font-size:0.72rem; color:var(--navy); line-height:1.7;
  margin-top:13px; word-break:break-all;
}

/* NOTE BOX */
.note {
  background:#fefce8; border:1px solid #fde68a;
  border-left:3px solid #f59e0b; border-radius:7px;
  padding:10px 13px; font-size:0.75rem; color:#78350f;
  margin-top:13px; line-height:1.5;
}

/* FORM */
.fgrp { margin-bottom:13px }
.fgrp label {
  display:block; font-size:0.68rem; font-weight:700;
  color:var(--muted); text-transform:uppercase;
  letter-spacing:0.6px; margin-bottom:5px;
}
.fgrp input {
  width:100%; padding:10px 12px;
  border:1.5px solid var(--border); border-radius:7px;
  font-family:'Sora',sans-serif; font-size:0.88rem;
  color:var(--text); outline:none; background:#fff;
  transition:border-color .2s, box-shadow .2s;
}
.fgrp input:focus {
  border-color:var(--teal);
  box-shadow:0 0 0 3px rgba(13,148,136,.1);
}
.fhint { font-size:0.67rem; color:var(--muted); margin-top:3px }
.btn {
  width:100%; padding:11px; background:var(--teal); color:#fff;
  border:none; border-radius:8px; font-family:'Sora',sans-serif;
  font-size:0.88rem; font-weight:700; cursor:pointer;
  transition:background .2s, transform .1s; margin-top:4px;
}
.btn:hover  { background:#0b7a70 }
.btn:active { transform:scale(.98) }

/* RESULT BOX */
#res-box { display:none; margin-top:15px; border-radius:10px; overflow:hidden; border:1px solid var(--border) }
.res-top { padding:15px 17px; display:flex; align-items:center; gap:12px }
.res-num { font-family:var(--mono); font-size:1.9rem; color:#fff; font-weight:700; line-height:1 }
.res-lbl { font-size:0.75rem; color:rgba(255,255,255,.75); margin-top:2px }
.res-badge {
  margin-left:auto; background:rgba(255,255,255,.2); color:#fff;
  padding:5px 12px; border-radius:20px; font-size:0.73rem; font-weight:700;
}
.res-tip {
  background:#f8fafc; padding:11px 17px;
  font-size:0.76rem; color:var(--muted);
  border-top:1px solid var(--border); line-height:1.5;
}

/* RISK LEGEND */
.rleg { display:flex; flex-direction:column; gap:9px }
.rrow { display:flex; align-items:center; justify-content:space-between }
.rpill {
  display:inline-flex; align-items:center; gap:5px;
  padding:4px 11px; border-radius:20px; font-size:0.73rem; font-weight:700;
}
.rpill.low      { background:#dcfce7; color:#166534 }
.rpill.moderate { background:#ffedd5; color:#9a3412 }
.rpill.high     { background:#fee2e2; color:#991b1b }

/* TABLES */
.tbl-wrap { overflow-x:auto }
table { width:100%; border-collapse:collapse; font-size:0.82rem }
thead tr { background:var(--navy); color:#fff }
th {
  padding:10px 14px; text-align:left;
  font-size:0.68rem; font-weight:700;
  text-transform:uppercase; letter-spacing:0.5px;
}
td { padding:9px 14px; border-bottom:1px solid #f1f5f9; color:var(--text) }
tbody tr:nth-child(even) { background:#f8fafc }
tbody tr:hover { background:var(--teal-l); transition:background .12s }

.rpill-sm {
  display:inline-flex; align-items:center; gap:4px;
  padding:2px 9px; border-radius:20px;
  font-size:0.69rem; font-weight:700;
}
.rpill-sm.low      { background:#dcfce7; color:#166534 }
.rpill-sm.moderate { background:#ffedd5; color:#9a3412 }
.rpill-sm.high     { background:#fee2e2; color:#991b1b }

.err-pos { color:#16a34a; font-weight:600; font-family:var(--mono); font-size:0.76rem }
.err-neg { color:#dc2626; font-weight:600; font-family:var(--mono); font-size:0.76rem }

/* CHART */
#chart-wrap { height:290px; position:relative }

/* RIGHT */
.right { display:flex; flex-direction:column; gap:18px }

footer {
  text-align:center; padding:17px;
  font-size:0.7rem; color:var(--muted);
  border-top:1px solid var(--border);
  background:#fff; margin-top:8px;
}
@media(max-width:900px) {
  .wrap { grid-template-columns:1fr }
  .hd-pills { display:none }
}
</style>
</head>
<body>

<header>
  <div class="logo">🦠</div>
  <div class="hd">
    <h1>Cholera Outbreak Prediction — Kano State, Nigeria</h1>
    <p>Linear Regression Model &nbsp;·&nbsp; Babatunde Elijah Olukunle &nbsp;·&nbsp; Landmark University &nbsp;·&nbsp; 22CD009310/2200405</p>
  </div>
  <div class="hd-pills">
    <span class="hpill">LOO-CV</span>
    <span class="hpill">Outlier Treated</span>
    <span class="hpill">2010–2019</span>
  </div>
</header>

<div class="wrap">

  <!-- LEFT PANEL -->
  <div>

    <!-- Metrics -->
    <div class="card">
      <div class="card-hd">Model Performance (LOO-CV)</div>
      <div class="metrics">
        <div class="met">
          <span class="v">{{ r2 }}</span>
          <span class="l">R² Score</span>
        </div>
        <div class="met">
          <span class="v">{{ rmse }}</span>
          <span class="l">RMSE</span>
        </div>
        <div class="met">
          <span class="v">{{ mse_k }}K</span>
          <span class="l">MSE</span>
        </div>
      </div>
      <div class="eq">
        Cases = {{ coef_pop }} × Population<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{{ coef_temp }} × Temperature<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ {{ coef_precip }} × Precipitation<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;+ {{ intercept }}
      </div>
      <div class="note">
        ⚠️ 2019 precipitation outlier (222in) replaced with
        median (41in) prior to training to prevent model distortion.
      </div>
    </div>

    <!-- Predict new data -->
    <div class="card">
      <div class="card-hd">Predict New Data Point</div>
      <div class="fgrp">
        <label>Population</label>
        <input type="number" id="inp-pop" value="12500000">
        <div class="fhint">Estimated population of Kano State</div>
      </div>
      <div class="fgrp">
        <label>Average Temperature (°F)</label>
        <input type="number" id="inp-temp" value="78" step="0.5">
        <div class="fhint">Annual average temperature</div>
      </div>
      <div class="fgrp">
        <label>Annual Precipitation (inches)</label>
        <input type="number" id="inp-precip" value="42">
        <div class="fhint">Total annual rainfall in inches</div>
      </div>
      <button class="btn" onclick="predictNew()">Run Prediction</button>

      <div id="res-box">
        <div class="res-top" id="res-top">
          <div>
            <div class="res-num" id="res-num">—</div>
            <div class="res-lbl">Predicted cholera cases</div>
          </div>
          <div class="res-badge" id="res-badge">—</div>
        </div>
        <div class="res-tip" id="res-tip">—</div>
      </div>
    </div>

    <!-- Risk Legend -->
    <div class="card">
      <div class="card-hd">Risk Classification</div>
      <div class="rleg">
        <div class="rrow">
          <span class="rpill low">🟢 Low Risk</span>
          <span style="font-size:.76rem;color:var(--muted)">< 500 cases</span>
        </div>
        <div class="rrow">
          <span class="rpill moderate">🟡 Moderate Risk</span>
          <span style="font-size:.76rem;color:var(--muted)">500 – 1,499</span>
        </div>
        <div class="rrow">
          <span class="rpill high">🔴 High Risk</span>
          <span style="font-size:.76rem;color:var(--muted)">≥ 1,500 cases</span>
        </div>
      </div>
    </div>

  </div>

  <!-- RIGHT PANEL -->
  <div class="right">

    <!-- Chart -->
    <div class="card">
      <div class="card-hd">Actual vs Predicted Cholera Cases — Kano State (2010–2019)</div>
      <div id="chart-wrap"><canvas id="chart"></canvas></div>
    </div>

    <!-- Results Table -->
    <div class="card">
      <div class="card-hd">Prediction Results with Risk Classification</div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Year</th>
              <th>Actual Cases</th>
              <th>Predicted Cases</th>
              <th>Error</th>
              <th>Risk Level</th>
            </tr>
          </thead>
          <tbody>
            {% for r in rows %}
            <tr>
              <td><strong>{{ r.year }}</strong></td>
              <td>{{ "{:,}".format(r.actual) }}</td>
              <td>{{ "{:,}".format(r.predicted) }}</td>
              <td class="{{ 'err-pos' if r.error >= 0 else 'err-neg' }}">
                {{ r.error_sign }}{{ "{:,}".format(r.error) }}
              </td>
              <td>
                <span class="rpill-sm {{ r.risk_cls }}">
                  {{ r.risk_icon }} {{ r.risk_label }}
                </span>
              </td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>

    <!-- Historical Dataset -->
    <div class="card">
      <div class="card-hd">Historical Dataset (2010–2019)</div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>Year</th>
              <th>Population</th>
              <th>Cases</th>
              <th>Deaths</th>
              <th>Temp (°F)</th>
              <th>Precip (in)</th>
            </tr>
          </thead>
          <tbody>
            {% for r in dataset %}
            <tr>
              <td><strong>{{ r.year }}</strong></td>
              <td>{{ "{:,}".format(r.population) }}</td>
              <td>{{ "{:,}".format(r.cases) }}</td>
              <td>{{ r.deaths }}</td>
              <td>{{ r.temp }}</td>
              <td>{{ r.precip }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>

  </div>
</div>

<footer>
  Linear Regression Model for Predicting Cholera Outbreak in Kano State, Nigeria &nbsp;|&nbsp;
  Babatunde Elijah Olukunle &nbsp;|&nbsp; 22CD009310/2200405 &nbsp;|&nbsp;
  Department of Computer Science, Landmark University &nbsp;|&nbsp; July 2026
</footer>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<script>
const years  = {{ years  | tojson }};
const actual = {{ actual | tojson }};
const pred   = {{ pred   | tojson }};

new Chart(document.getElementById('chart').getContext('2d'), {
  type: 'bar',
  data: {
    labels: years,
    datasets: [
      {
        label: 'Actual Cases',
        data: actual,
        backgroundColor: 'rgba(11,31,58,0.78)',
        borderColor: '#0b1f3a',
        borderWidth: 1,
        borderRadius: 4,
      },
      {
        label: 'Predicted Cases',
        data: pred,
        backgroundColor: 'rgba(13,148,136,0.72)',
        borderColor: '#0d9488',
        borderWidth: 1,
        borderRadius: 4,
      }
    ]
  },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'top',
        labels: { font: { family: 'Sora', size: 11 }, boxWidth: 13, padding: 14 }
      },
      tooltip: {
        callbacks: {
          label: c => ` ${c.dataset.label}: ${c.parsed.y.toLocaleString()} cases`
        }
      }
    },
    scales: {
      x: {
        grid: { color: 'rgba(0,0,0,0.04)' },
        ticks: { font: { family: 'Sora', size: 10 } }
      },
      y: {
        grid: { color: 'rgba(0,0,0,0.04)' },
        ticks: {
          font: { family: 'Sora', size: 10 },
          callback: v => v.toLocaleString()
        },
        title: {
          display: true, text: 'Cholera Cases',
          font: { family: 'Sora', size: 11 }, color: '#64748b'
        }
      }
    }
  }
});

async function predictNew() {
  const pop    = parseFloat(document.getElementById('inp-pop').value);
  const temp   = parseFloat(document.getElementById('inp-temp').value);
  const precip = parseFloat(document.getElementById('inp-precip').value);
  if (!pop || !temp || isNaN(precip)) {
    alert('Please fill in all three fields.'); return;
  }
  const res  = await fetch(`/predict?pop=${pop}&temp=${temp}&precip=${precip}`);
  const data = await res.json();
  document.getElementById('res-box').style.display  = 'block';
  document.getElementById('res-num').textContent    = data.cases.toLocaleString();
  document.getElementById('res-badge').textContent  = data.icon + ' ' + data.label;
  document.getElementById('res-top').style.background = data.color;
  const tips = {
    'Low Risk':      '✅ Routine surveillance. Maintain current WASH infrastructure.',
    'Moderate Risk': '⚠️ Enhanced monitoring advised. Pre-position oral rehydration supplies.',
    'High Risk':     '🚨 Alert public health authorities. Deploy emergency response teams.'
  };
  document.getElementById('res-tip').textContent = tips[data.label] || '';
}
</script>
</body>
</html>
"""


@app.route('/')
def index():
    dataset = [
        {
            'year': int(row['Year']),
            'population': int(row['population']),
            'cases': int(row['cholera_cases']),
            'deaths': int(row['cholera_deaths']),
            'temp': row['temperature'],
            'precip': int(RAW_DATA['precipitation'][i])  # show original
        }
        for i, (_, row) in enumerate(df.iterrows())
    ]
    return render_template_string(HTML,
        r2=R2,
        rmse=RMSE,
        mse_k=round(MSE / 1000, 1),
        coef_pop=COEF['population'],
        coef_temp=COEF['temperature'],
        coef_precip=COEF['precipitation'],
        intercept=f"{INTERCEPT:,.2f}",
        rows=table_rows,
        dataset=dataset,
        years=df['Year'].tolist(),
        actual=y_all.tolist(),
        pred=y_pred_arr.tolist(),
    )


@app.route('/predict')
def predict():
    pop    = request.args.get('pop',    type=float)
    temp   = request.args.get('temp',   type=float)
    precip = request.args.get('precip', type=float)
    if pop is None or temp is None or precip is None:
        return jsonify({'error': 'Missing parameters'}), 400
    cases = predict_new(pop, temp, precip)
    label, color, icon, _ = classify_risk(cases)
    return jsonify({'cases': cases, 'label': label,
                    'color': color, 'icon': icon})


if __name__ == '__main__':
    print("\n" + "=" * 58)
    print("  Cholera Outbreak Prediction — Kano State, Nigeria")
    print("  Babatunde Elijah Olukunle | Landmark University")
    print("=" * 58)
    print(f"  ✅ Outlier treated | LOO-CV on 9 records (2010–2019)")
    print(f"  📊 R² = {R2}  |  RMSE = {RMSE}  |  MSE = {MSE:,.2f}")
    print(f"  🌐 Open browser → http://127.0.0.1:5000")
    print("=" * 58 + "\n")
    app.run(debug=True, port=5000)
