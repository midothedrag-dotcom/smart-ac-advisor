"""Smart AC Advisor - AI311 final project (one file, no classes).

Steps:  1) normalise inputs (Lab 1)        2) KNN and softmax predict a mode (Labs 5, 9)
        3) Bayes updates "too hot" belief (Labs 6-7)   4) rules pick the final mode (Labs 2-3)

Install:  pip install numpy pandas streamlit
Tests:    python smart_ac_advisor.py
App:      streamlit run smart_ac_advisor.py
The data is synthetic and is stored as CSV text (DATA_CSV) at the bottom of this file.
"""
from io import StringIO

import numpy as np

FEATURES = ["room_temp", "outdoor_temp", "humidity", "occupied"]
MODES = ["Off", "Eco (26C)", "Cool (24C)", "Strong (22C)"]


# ---------------------------------------------------------------- 1. DATA
def load_data():
    """Read the dataset. Columns: the 4 features, then the mode (0-3)."""
    data = np.loadtxt(StringIO(DATA_CSV), delimiter=",", skiprows=1)     # skip the header row
    X = data[:, :4]
    y = data[:, 4].astype(int)
    return X, y


# ---------------------------------------------------------------- 2. NORMALISE (Lab 1)
def normalise(X, mean, std):
    """z = (x - mean) / std, so every feature has a similar scale."""
    return (X - mean) / std


# ---------------------------------------------------------------- 3. KNN (Lab 5)
def knn_predict(z, Z_train, y_train, k=7):
    """Algorithm:
    1. Measure the distance from the new case to every training case.
    2. Keep the k closest cases.
    3. Count their modes; vote share = probability of each mode."""
    distances = np.sqrt(np.sum((Z_train - z) ** 2, axis=1))     # step 1
    nearest = np.argsort(distances)[:k]                          # step 2
    votes = np.bincount(y_train[nearest], minlength=4)           # step 3
    return votes / k, nearest, distances[nearest]


# ---------------------------------------------------------------- 4. SOFTMAX (Lab 9)
def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))     # subtract max for stability
    return e / e.sum(axis=-1, keepdims=True)


def softmax_train(Z, y, lr=0.5, epochs=500):
    """Algorithm (gradient descent):
    1. Start with all weights = 0.
    2. Repeat: score = inputs x weights -> probabilities = softmax(score).
    3. Error = probabilities - true answer (one-hot).
    4. Move the weights a little against the error."""
    A = np.column_stack([Z, np.ones(len(Z))])                    # extra column of 1s = bias
    W = np.zeros((A.shape[1], 4))                                # step 1
    answers = np.eye(4)[y]                                       # one-hot true labels
    for _ in range(epochs):
        probs = softmax(A @ W)                                   # step 2
        error = probs - answers                                  # step 3
        W = W - lr * (A.T @ error) / len(A)                      # step 4
    return W


def softmax_predict(z, W):
    return softmax(np.append(z, 1.0) @ W)


# ---------------------------------------------------------------- 5. BAYES (Labs 6-7)
# How likely is each feeling if the room IS too hot / is NOT too hot (our assumptions).
FEEL_IF_HOT = {-1: 0.05, 0: 0.15, 1: 0.80}
FEEL_IF_NOT = {-1: 0.30, 0: 0.60, 1: 0.10}


def bayes_update(prior, feeling):
    """Bayes' rule:  P(hot | feeling) = P(feeling | hot) * P(hot) / P(feeling)"""
    hot_part = FEEL_IF_HOT[feeling] * prior
    not_part = FEEL_IF_NOT[feeling] * (1 - prior)
    return hot_part / (hot_part + not_part)


# ---------------------------------------------------------------- 6. RULES (Labs 2-3)
def apply_rules(inp, belief):
    """IF-THEN rules, checked in order. The first rule that matches decides."""
    if inp["occupied"] == 0:
        return 0, "Rule 1: nobody in the room -> Off"
    if inp["room_temp"] <= 22:
        return 0, "Rule 2: room is already cool (<= 22C) -> Off"
    if inp["room_temp"] >= 35:
        return 3, "Rule 3: room is very hot (>= 35C) -> Strong"
    if belief < 0.25:
        return 0, f"Rule 4: belief 'too hot' = {belief:.2f} (< 0.25) -> Off"
    if belief < 0.50:
        return 1, f"Rule 5: belief 'too hot' = {belief:.2f} (0.25-0.50) -> Eco"
    if belief < 0.80:
        return 2, f"Rule 6: belief 'too hot' = {belief:.2f} (0.50-0.80) -> Cool"
    return 3, f"Rule 7: belief 'too hot' = {belief:.2f} (>= 0.80) -> Strong"


def check_input(inp):
    """Reject bad input before using it."""
    for name in FEATURES + ["feeling"]:
        value = inp.get(name)
        if value is None or not np.isfinite(value):
            raise ValueError(f"missing or invalid value: {name}")
    if not 10 <= inp["room_temp"] <= 50 or not 0 <= inp["outdoor_temp"] <= 60:
        raise ValueError("temperature is outside the accepted range")
    if not 0 <= inp["humidity"] <= 100:
        raise ValueError("humidity must be between 0 and 100")
    if inp["occupied"] not in (0, 1) or inp["feeling"] not in (-1, 0, 1):
        raise ValueError("occupied must be 0/1 and feeling must be -1/0/1")


# ---------------------------------------------------------------- 7. TRAIN AND ADVISE
def train():
    """Load data, split 240 train / 60 test, normalise, train softmax."""
    X, y = load_data()
    model = {"X_train": X[:240], "y_train": y[:240], "X_test": X[240:], "y_test": y[240:]}
    model["mean"] = model["X_train"].mean(axis=0)
    model["std"] = model["X_train"].std(axis=0)
    model["Z_train"] = normalise(model["X_train"], model["mean"], model["std"])
    model["W"] = softmax_train(model["Z_train"], model["y_train"])
    return model


def advise(inp, model, which="knn"):
    check_input(inp)
    x = np.array([inp[f] for f in FEATURES], dtype=float)
    z = normalise(x, model["mean"], model["std"])

    p_knn, nearest, dist = knn_predict(z, model["Z_train"], model["y_train"])
    p_lin = softmax_predict(z, model["W"])
    p = p_knn if which == "knn" else p_lin

    # Link between model and Bayes: model probabilities -> prior belief "too hot"
    prior = p[2] + p[3] + 0.5 * p[1]
    belief = bayes_update(prior, int(inp["feeling"]))
    mode, rule = apply_rules(inp, belief)

    training_range = [(20, 36), (10, 44), (25, 90), (0, 1)]
    warnings = [f"{f} is outside the training data range" for f, (lo, hi) in zip(FEATURES, training_range)
                if not lo <= inp[f] <= hi]
    best = int(np.argmax(p_lin))
    return {"mode": mode, "mode_name": MODES[mode], "rule": rule, "knn": p_knn, "linear": p_lin,
            "prior": prior, "belief": belief, "warnings": warnings,
            "neighbors": model["X_train"][nearest], "neighbor_modes": model["y_train"][nearest], "dist": dist,
            "contrib": z * model["W"][:-1, best]}      # weight x value for each feature


def evaluate(model):
    """Accuracy and confusion matrix on the 60 test cases the models never saw."""
    Z = normalise(model["X_test"], model["mean"], model["std"])
    y = model["y_test"]
    majority = int(np.argmax(np.bincount(model["y_train"])))       # baseline: always the most common mode
    guesses = {
        "KNN": [int(np.argmax(knn_predict(z, model["Z_train"], model["y_train"])[0])) for z in Z],
        "Softmax": [int(np.argmax(softmax_predict(z, model["W"]))) for z in Z],
        "Majority": [majority] * len(y),
    }
    result = {}
    for name, pred in guesses.items():
        matrix = np.zeros((4, 4), dtype=int)                       # rows = true, columns = predicted
        for true, guess in zip(y, pred):
            matrix[true, guess] += 1
        result[name] = {"accuracy": float(np.mean(np.array(pred) == y)), "matrix": matrix}
    return result


# ---------------------------------------------------------------- 8. TESTS
def run_tests():
    model = train()
    case = lambda room, out, hum, occ, feel: {"room_temp": room, "outdoor_temp": out, "humidity": hum,
                                              "occupied": occ, "feeling": feel}

    def is_rejected(inp):
        try:
            advise(inp, model)
            return False
        except ValueError:
            return True

    hot = advise(case(30, 35, 60, 1, 1), model)
    cold = advise(case(30, 35, 60, 1, -1), model)
    tests = [
        ("1 normal: hot afternoon, feels hot", advise(case(31, 36, 60, 1, 1), model)["mode"] >= 2),
        ("2 normal: empty room", advise(case(32, 38, 70, 0, 1), model)["mode"] == 0),
        ("3 normal: cool room, feels cold", advise(case(20, 15, 40, 1, -1), model)["mode"] == 0),
        ("4 normal: mild day, feels fine", advise(case(25, 22, 45, 1, 0), model)["mode"] <= 1),
        ("5 extreme heat 38C", advise(case(38, 44, 80, 1, 1), model)["mode"] == 3),
        ("6 challenging: humid, feels fine", advise(case(27, 28, 88, 1, 0), model)["mode"] <= 2),
        ("7 conflict: 'cold' feeling gives lower belief and mode than 'hot'",
         cold["belief"] < hot["belief"] and cold["mode"] <= hot["mode"]),
        ("8 invalid: humidity 150", is_rejected(case(25, 25, 150, 1, 0))),
        ("9 invalid: missing temperature", is_rejected(case(float("nan"), 25, 50, 1, 0))),
        ("10 unseen: outdoor 48C gives a warning", len(advise(case(30, 48, 50, 1, 1), model)["warnings"]) > 0),
    ]
    for name, passed in tests:
        print("PASS" if passed else "FAIL", name)
    print(f"{sum(p for _, p in tests)}/{len(tests)} tests passed\n")
    for name, r in evaluate(model).items():
        print(f"{name:9s} accuracy: {r['accuracy']:.2f}")
    print("KNN confusion matrix (rows = true mode, columns = predicted mode):")
    print(evaluate(model)["KNN"]["matrix"])


# ---------------------------------------------------------------- 9. APP
def run_app():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Smart AC Advisor")
    model = st.cache_resource(train)()
    st.title("Smart AC Advisor")
    st.caption("Educational prototype on synthetic data.")

    room = st.sidebar.slider("Room temperature (C)", 16.0, 40.0, 29.0)
    outdoor = st.sidebar.slider("Outdoor temperature (C)", 0.0, 50.0, 34.0)
    humidity = st.sidebar.slider("Humidity (%)", 10.0, 100.0, 60.0)
    occupied = int(st.sidebar.checkbox("Someone is in the room", True))
    feeling = {"Cold": -1, "Fine": 0, "Hot": 1}[st.sidebar.radio("How do you feel?", ["Cold", "Fine", "Hot"], index=2)]
    which = {"KNN": "knn", "Softmax": "linear"}[st.sidebar.radio("Model that gives the prior", ["KNN", "Softmax"])]

    try:
        r = advise({"room_temp": room, "outdoor_temp": outdoor, "humidity": humidity,
                    "occupied": occupied, "feeling": feeling}, model, which)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    st.header(f"Recommendation: {r['mode_name']}")
    st.write(r["rule"])
    for w in r["warnings"]:
        st.warning(w)

    left, right = st.columns(2)
    left.subheader("1. Model probabilities")
    left.bar_chart(pd.DataFrame({"KNN": r["knn"], "Softmax": r["linear"]}, index=MODES))
    right.subheader("2. Why softmax says that")
    right.bar_chart(pd.Series(r["contrib"], index=FEATURES))
    left, right = st.columns(2)
    left.subheader("3. Belief 'too hot' before and after Bayes")
    left.bar_chart(pd.Series({"Before (from model)": r["prior"], "After (Bayes)": r["belief"]}))
    results = evaluate(model)
    right.subheader("4. Test accuracy")
    right.bar_chart(pd.Series({name: v["accuracy"] for name, v in results.items()}))

    st.subheader("Closest past cases (KNN evidence)")
    st.dataframe({**{f: r["neighbors"][:, i] for i, f in enumerate(FEATURES)},
                  "mode": [MODES[m] for m in r["neighbor_modes"]], "distance": r["dist"]})
    st.subheader("KNN confusion matrix (test set)")
    st.dataframe(results["KNN"]["matrix"])


# ---------------------------------------------------------------- DATASET (CSV text)
DATA_CSV = """room_temp,outdoor_temp,humidity,occupied,mode
30.19,40.49,25.40,0,0
24.32,29.83,71.88,1,1
20.66,11.37,68.98,0,0
20.26,34.19,67.70,1,0
33.01,29.35,69.68,0,0
34.60,38.08,63.11,0,0
29.71,28.09,32.49,1,2
31.67,37.65,68.50,1,2
28.70,43.90,25.43,1,1
34.96,21.92,36.88,1,2
33.05,15.81,52.36,0,0
20.04,23.32,49.59,1,0
33.72,35.60,32.73,0,0
20.54,24.93,52.75,1,0
31.67,30.00,65.54,1,2
22.81,14.33,49.54,1,0
33.81,34.69,71.05,1,3
28.66,19.52,40.01,1,1
24.80,16.48,34.35,1,0
26.76,39.34,73.68,1,2
20.45,29.19,68.47,1,0
21.99,26.47,52.91,1,0
30.73,40.56,33.89,1,2
30.36,12.92,68.14,1,2
29.85,33.67,73.75,1,2
26.14,21.15,35.66,1,1
35.96,15.96,69.80,0,0
35.69,32.94,48.12,0,0
30.97,22.34,84.48,1,2
30.41,21.22,73.85,0,0
31.02,42.09,42.79,1,2
26.22,16.78,85.97,1,1
22.16,27.41,26.64,1,0
31.54,10.82,37.01,1,1
28.41,15.55,40.72,1,1
24.96,40.04,72.59,1,1
27.77,36.83,59.20,1,1
34.23,28.93,55.18,1,3
34.94,17.56,39.46,1,2
25.72,28.96,74.17,1,1
29.14,10.41,32.61,1,1
25.15,34.24,41.08,0,0
29.51,34.37,77.41,1,2
25.41,31.97,54.32,1,0
26.27,30.79,81.99,0,0
34.24,12.51,64.11,1,3
23.63,18.38,76.32,1,0
29.97,29.53,37.18,1,2
21.34,23.40,45.55,1,0
33.32,43.73,49.49,1,3
32.59,41.41,57.12,0,0
23.83,15.17,55.71,1,0
34.02,30.06,78.46,1,3
20.94,33.67,36.26,1,0
25.38,14.64,80.35,1,1
22.40,20.63,82.79,1,0
27.21,34.34,29.91,1,0
32.74,40.64,25.61,1,2
23.69,21.62,44.03,0,0
20.83,18.12,51.05,1,0
26.47,37.94,88.08,1,2
23.18,29.89,29.64,1,0
21.45,26.20,75.78,0,0
29.29,18.71,55.90,1,1
24.78,12.47,33.44,1,0
30.75,10.61,48.80,1,1
23.19,29.72,49.76,1,0
35.07,16.50,40.83,0,0
25.84,43.17,44.13,1,1
21.69,13.65,52.29,0,0
30.07,25.37,87.55,1,3
34.83,23.42,54.83,1,3
27.05,17.90,86.76,1,1
35.27,35.46,26.98,0,0
28.00,31.89,29.30,1,1
26.80,34.68,26.81,1,1
29.92,12.82,68.29,1,2
35.92,21.99,39.32,0,0
35.18,27.67,62.47,1,3
27.36,24.51,76.70,1,1
32.12,11.38,46.57,0,0
27.96,16.60,40.97,0,0
28.47,42.13,72.15,0,0
32.57,15.53,55.93,1,2
26.63,38.97,34.70,1,1
31.75,37.95,30.68,0,0
31.38,23.30,72.92,1,2
34.91,25.87,80.93,1,3
21.84,38.02,82.87,1,0
31.66,33.14,58.16,0,0
34.84,38.46,34.97,1,3
35.49,35.76,39.67,1,3
20.24,33.50,54.48,1,0
33.82,41.04,80.37,1,3
35.70,37.98,67.26,1,3
35.32,16.09,42.82,0,0
22.38,35.44,74.14,1,0
35.56,12.95,53.30,1,3
34.24,24.48,88.88,1,3
33.16,23.49,52.87,1,2
27.68,16.87,79.42,1,1
23.72,41.89,25.95,0,0
32.83,13.22,71.68,1,3
34.78,10.17,50.90,1,2
24.26,20.98,57.44,1,0
28.62,43.69,37.92,0,0
27.08,19.00,85.42,1,1
34.90,38.24,37.98,1,3
20.65,15.89,61.50,1,0
31.71,29.94,63.83,1,2
29.83,42.59,80.80,1,3
20.45,34.36,55.33,1,0
31.51,43.34,78.94,1,3
20.26,29.53,59.05,1,0
32.13,43.43,87.16,1,3
28.20,38.46,71.58,0,0
34.87,36.46,84.29,1,3
21.06,40.21,86.25,1,1
33.46,31.47,77.15,0,0
21.07,22.12,32.95,1,0
25.51,27.96,33.09,1,1
26.88,17.70,65.06,1,1
35.46,36.44,42.63,1,3
29.00,15.78,50.03,0,0
24.14,29.62,36.30,1,0
23.87,28.22,74.54,1,1
34.21,32.84,80.54,1,3
23.61,35.86,33.63,1,0
21.99,13.73,58.59,1,0
24.61,31.25,50.68,1,0
29.38,24.07,76.35,1,2
28.87,30.88,55.22,1,2
32.96,33.60,72.50,0,0
28.97,29.91,61.80,1,2
24.61,34.92,88.59,1,1
26.61,27.68,52.28,1,1
33.09,25.74,89.20,1,3
30.02,19.75,52.00,1,2
35.35,17.79,36.87,0,0
25.91,33.64,75.84,1,1
28.84,33.65,42.66,1,1
29.50,16.65,61.77,1,2
33.57,43.04,66.99,1,3
22.33,32.82,37.98,1,0
26.50,28.06,27.24,1,1
34.56,38.60,89.16,1,3
20.69,26.54,78.13,1,0
33.16,26.18,33.04,1,2
26.65,18.78,80.12,1,1
33.28,15.31,41.78,1,2
20.16,34.20,41.07,1,0
25.84,38.70,75.22,1,1
21.26,33.05,74.23,1,0
30.44,22.54,79.99,0,0
24.38,29.57,33.88,1,0
31.24,29.16,73.59,0,0
35.10,41.84,55.54,1,3
22.03,23.18,46.18,0,0
33.84,15.60,72.73,1,3
20.95,39.82,79.93,0,0
26.09,40.42,45.96,1,1
26.88,11.64,35.06,1,1
27.82,16.74,89.46,0,0
35.62,31.63,84.75,1,3
32.41,36.82,43.84,0,0
24.94,30.63,77.94,0,0
24.32,16.51,30.83,0,0
33.81,14.00,84.32,1,3
34.10,27.20,75.35,0,0
28.17,37.73,37.80,1,1
25.51,17.38,44.22,1,0
35.92,12.55,63.71,0,0
25.06,28.74,48.12,0,0
22.92,16.52,72.86,1,0
34.08,12.29,63.50,0,0
33.00,36.29,38.46,1,3
30.69,37.92,64.66,1,3
35.33,23.54,25.91,1,2
34.81,20.00,32.26,1,2
31.97,19.42,35.48,0,0
33.77,22.27,47.99,1,3
23.95,29.61,25.77,1,0
22.26,27.95,85.44,1,1
30.72,22.08,40.57,0,0
31.43,31.67,42.59,1,2
22.67,32.98,49.42,1,0
26.33,28.98,86.15,1,1
34.56,23.17,47.87,0,0
28.98,31.21,53.02,1,2
29.25,30.12,44.40,0,0
23.11,21.57,88.46,1,1
28.42,20.31,48.72,0,0
28.37,28.56,30.43,1,1
21.42,30.82,67.77,0,0
35.71,30.77,71.58,1,3
29.14,23.02,49.20,1,2
20.10,29.24,38.74,1,0
32.36,43.52,51.60,0,0
35.65,24.55,53.54,1,3
29.44,38.66,89.69,1,2
25.11,12.77,80.80,1,1
23.00,39.76,65.36,1,1
30.76,42.02,37.60,1,2
23.12,18.90,69.71,1,0
29.24,10.41,74.33,0,0
29.64,26.42,29.90,1,1
35.40,16.21,49.67,1,3
21.16,43.04,46.25,1,0
28.00,40.52,62.08,1,2
31.91,42.66,67.45,1,3
22.84,30.53,36.79,0,0
26.21,27.52,55.53,1,1
21.01,38.31,89.49,0,0
31.61,32.18,26.03,1,2
21.40,18.45,49.11,1,0
26.32,41.77,46.73,1,1
33.98,24.95,51.36,1,2
27.56,36.30,81.50,1,2
34.60,27.03,53.49,1,3
32.25,16.23,82.40,0,0
34.65,20.06,62.41,1,3
22.04,29.53,52.60,1,0
21.18,14.86,41.40,1,0
21.13,10.47,78.53,0,0
33.90,24.75,66.87,1,2
30.15,35.91,38.79,1,2
27.95,30.88,33.45,0,0
22.62,21.02,33.15,1,0
30.78,34.39,84.09,1,3
25.09,26.47,51.22,0,0
31.37,43.98,78.32,1,3
27.37,36.39,83.20,1,2
28.12,38.24,39.71,0,0
32.63,18.82,27.12,1,2
21.48,15.18,36.72,0,0
29.26,16.78,75.24,1,2
23.16,24.70,26.00,1,0
32.93,27.41,61.67,1,3
27.82,16.62,37.43,0,0
35.82,36.52,74.83,0,0
22.93,39.53,56.16,1,0
35.41,20.74,60.69,1,3
32.81,27.27,44.07,0,0
27.70,30.21,54.68,1,1
33.02,34.56,27.97,0,0
29.65,15.01,77.62,0,0
30.48,19.55,83.99,1,2
34.62,34.84,73.92,1,3
21.04,29.32,57.22,1,0
33.36,40.60,79.85,0,0
26.11,25.23,25.25,1,0
25.21,23.82,68.29,1,1
35.90,20.42,74.88,1,3
32.50,17.87,46.23,1,2
27.77,32.13,80.68,1,2
26.76,19.00,25.01,1,0
34.04,39.32,66.09,1,3
21.39,19.20,44.57,1,0
31.33,32.89,65.86,1,2
32.63,29.32,41.34,1,2
32.79,31.37,38.64,1,2
25.16,40.44,65.70,0,0
32.75,15.78,57.30,1,2
23.61,15.09,37.17,1,0
25.80,14.14,82.60,0,0
26.68,12.60,82.36,1,1
28.66,28.16,60.72,1,1
21.80,15.63,70.90,0,0
26.51,37.44,54.34,1,1
20.00,10.77,77.09,0,0
31.91,22.74,79.20,1,3
33.63,26.09,74.67,0,0
22.22,17.36,40.80,0,0
31.26,22.10,26.59,0,0
33.14,17.57,67.79,0,0
35.71,19.58,51.73,1,3
33.50,41.51,83.13,0,0
26.79,24.18,80.89,1,2
35.68,23.12,59.69,1,3
35.58,30.78,49.53,1,3
28.06,32.58,71.34,1,1
32.06,32.45,71.11,1,3
34.62,12.88,69.35,1,3
27.62,29.78,79.76,1,1
33.82,35.02,62.53,0,0
31.23,37.05,58.54,1,3
24.70,30.01,58.60,0,0
32.28,14.44,82.78,1,3
29.13,12.85,48.84,1,1
21.50,20.98,79.72,0,0
26.26,41.54,57.82,1,1
21.18,26.07,30.55,1,0
27.62,40.45,54.18,1,2
26.86,25.63,43.93,1,1
26.78,35.67,59.31,0,0
29.38,26.49,80.47,1,2
21.96,34.10,36.66,0,0
34.94,20.78,55.89,1,3
30.94,40.26,62.86,1,2
33.18,19.03,75.04,1,3
"""


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        inside_streamlit = get_script_run_ctx() is not None
    except Exception:
        inside_streamlit = False
    run_app() if inside_streamlit else run_tests()