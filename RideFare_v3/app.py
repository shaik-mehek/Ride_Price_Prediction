# ── app.py — RideFare India v3.0 — Industry-Grade XGBoost Pricing API ────────
#
# 
#
# Run: python app.py
# API: POST /predict  →  fare, tier, surge, metrics, source
# ─────────────────────────────────────────────────────────────────────────────

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os
import math

app  = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model_artifacts')

MODELS_LOADED = False
xgb_reg = encoders = metrics_data = business_logic = feat_names = None

try:
    xgb_reg        = joblib.load(os.path.join(MODEL_DIR, 'xgb_regressor.pkl'))
    encoders        = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
    feat_names      = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
    business_logic  = joblib.load(os.path.join(MODEL_DIR, 'business_logic.pkl'))
    metrics_data    = joblib.load(os.path.join(MODEL_DIR, 'model_metrics.pkl'))
    MODELS_LOADED   = True

    print("=" * 60)
    print("  ✅ XGBoost model loaded successfully!")
    print(f"     R² Score        : {metrics_data.get('r2_score')}")
    print(f"     MAE             : ₹{metrics_data.get('mae')}")
    print(f"     RMSE            : ₹{metrics_data.get('rmse')}")
    print(f"     Within ±15%     : {metrics_data.get('within_15pct')}%")
    print(f"     Max SHAP feat   : {metrics_data.get('max_shap_pct')}%")
    print(f"     Duration in model: {metrics_data.get('duration_in_model')}")
    print(f"     Distance in model: {metrics_data.get('distance_in_model')}")
    print("=" * 60)

except Exception as e:
    MODELS_LOADED = False
    print(f"⚠️  Models not loaded ({e}). Run Colab notebook first.")
    print("   Using rule-based fallback engine.")


# ─────────────────────────────────────────────────────────────────────────────
# BUSINESS LOGIC CONSTANTS (fallback — also loaded from business_logic.pkl)
# ─────────────────────────────────────────────────────────────────────────────

PER_KM_RATE   = {'Economy': 13, 'Premium': 18, 'Bike': 7,  'SUV': 24}
BASE_FARE     = {'Economy': 30, 'Premium': 60, 'Bike': 15, 'SUV': 100}
TIME_SURGE    = {'Morning': 1.20, 'Afternoon': 1.00, 'Evening': 1.28, 'Night': 1.35}
LOC_MULT      = {'Urban': 1.10, 'Suburban': 1.00, 'Rural': 0.90}
LOYALTY_DISC  = {'Regular': 0.00, 'Silver': 0.05, 'Gold': 0.10}

SPEED_TABLE = {
    ('Economy', 'Morning'): 10, ('Economy', 'Afternoon'): 20,
    ('Economy', 'Evening'): 8,  ('Economy', 'Night'): 25,
    ('Premium', 'Morning'): 15, ('Premium', 'Afternoon'): 28,
    ('Premium', 'Evening'): 12, ('Premium', 'Night'): 35,
    ('Bike',    'Morning'): 18, ('Bike',    'Afternoon'): 28,
    ('Bike',    'Evening'): 15, ('Bike',    'Night'): 35,
    ('SUV',     'Morning'): 12, ('SUV',     'Afternoon'): 25,
    ('SUV',     'Evening'): 10, ('SUV',     'Night'): 30,
}
DEFAULT_SPEED = 20

# Competitor market rates (estimated — not real-time)
MARKET_BASE = {
    'Bike':    {'uber': (20, 8, 1.8),   'rapido': (15, 6, 1.4),  'ola': (18, 7, 1.6),   'namma': (12, 5, 1.2)},
    'Economy': {'uber': (35, 14, 2.8),  'rapido': (25, 11, 2.2), 'ola': (30, 13, 2.5),  'namma': (22, 10, 2.0)},
    'Premium': {'uber': (70, 20, 4.5),  'rapido': (55, 16, 3.5), 'ola': (65, 18, 4.0),  'namma': (50, 15, 3.2)},
    'SUV':     {'uber': (110, 26, 6.0), 'rapido': (90, 22, 5.0), 'ola': (100, 24, 5.5), 'namma': (80, 20, 4.5)},
}

RIDE_DISC = {0: 0.0, 5: 0.00, 20: 0.02, 60: 0.04, 150: 0.06}


# ─────────────────────────────────────────────────────────────────────────────
# GPS HELPER
# ─────────────────────────────────────────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line GPS distance (haversine formula)."""
    R    = 6371
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a    = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlam/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ─────────────────────────────────────────────────────────────────────────────
# DEMAND RATIO HELPER
# ─────────────────────────────────────────────────────────────────────────────

def get_demand_ratio(time_of_day: str, day_type: str) -> tuple:
    """Return (demand_ratio, num_riders, num_drivers) based on time + day."""
    base_ratio = {
        'Morning': 1.30, 'Afternoon': 1.00, 'Evening': 1.60, 'Night': 1.20
    }.get(time_of_day, 1.0)

    day_adj = {'Weekday': 1.00, 'Weekend': 1.08, 'Holiday': 1.15}.get(day_type, 1.0)
    demand_ratio = min(base_ratio * day_adj, 2.5)

    # Derive rider/driver counts from ratio
    num_drivers = 50
    num_riders  = int(num_drivers * demand_ratio)
    return demand_ratio, num_riders, num_drivers


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE BUILDER — matches Colab v2 FEATURES list EXACTLY (29 features)
# ─────────────────────────────────────────────────────────────────────────────

def build_features_v3(data: dict):
    """
    Build the 29-feature vector matching Colab v2 training exactly.
    Duration is NOT used — distance_km is derived from GPS or speed estimate.
    """

    vehicle       = data.get('vehicle', 'Economy')
    time_of_day   = data.get('time_of_day', 'Afternoon')
    location_cat  = data.get('location_category', 'Urban')
    loyalty       = data.get('loyalty', 'Regular')
    day_type      = data.get('day_type', 'Weekday')
    avg_rating    = float(data.get('rating', 4.3))
    past_rides    = int(data.get('past_rides', 20))

    # ── Distance: GPS if coords given, else use speed estimate ────────────────
    if all(k in data for k in ['pickup_lat', 'pickup_lon', 'drop_lat', 'drop_lon']):
        straight_km  = haversine_km(
            float(data['pickup_lat']), float(data['pickup_lon']),
            float(data['drop_lat']),  float(data['drop_lon'])
        )
        distance_km  = round(straight_km * 1.30, 2)
    else:
        distance_km = float(data.get('distance_km', 10.0))

    # ── Business logic ────────────────────────────────────────────────────────
    per_km  = PER_KM_RATE.get(vehicle, 13)
    base_f  = BASE_FARE.get(vehicle, 30)
    t_surge = TIME_SURGE.get(time_of_day, 1.0)
    loc_m   = LOC_MULT.get(location_cat, 1.0)
    loy_d   = LOYALTY_DISC.get(loyalty, 0.0)

    km_fare       = distance_km * per_km
    computed_base = base_f + km_fare
    surge_applied = computed_base * t_surge * loc_m
    post_discount = surge_applied * (1 - loy_d)
    loyalty_sig   = loy_d * post_discount

    # ── Demand ────────────────────────────────────────────────────────────────
    demand_ratio, num_riders, num_drivers = get_demand_ratio(time_of_day, day_type)
    driver_short   = max(0, num_riders - num_drivers)
    demand_cat     = min(4, int(demand_ratio / 0.4))
    demand_x_dist  = demand_ratio * distance_km
    demand_x_surge = demand_ratio * t_surge
    short_x_demand = driver_short * demand_ratio
    riders_x_short = num_riders * driver_short
    dist_x_surge   = distance_km * t_surge
    dist_x_loc     = distance_km * loc_m

    # ── Quality ───────────────────────────────────────────────────────────────
    rat_x_loy  = avg_rating * (1 - loy_d)
    rides_x_rat= past_rides * avg_rating

    # ── Transforms ────────────────────────────────────────────────────────────
    log_dist  = np.log1p(distance_km)
    sqrt_dist = np.sqrt(distance_km)

    # ── Encode categoricals ───────────────────────────────────────────────────
    if encoders is not None:
        try:
            veh_enc  = int(encoders['Vehicle_Type'].transform([vehicle])[0])
            time_enc = int(encoders['Time_of_Booking'].transform([time_of_day])[0])
            loc_enc  = int(encoders['Location_Category'].transform([location_cat])[0])
        except Exception:
            veh_enc  = {'Economy': 0, 'Premium': 1}.get(vehicle, 0)
            time_enc = {'Afternoon': 0, 'Evening': 1, 'Morning': 2, 'Night': 3}.get(time_of_day, 1)
            loc_enc  = {'Rural': 0, 'Suburban': 1, 'Urban': 2}.get(location_cat, 2)
    else:
        veh_enc  = {'Economy': 0, 'Premium': 1}.get(vehicle, 0)
        time_enc = {'Afternoon': 0, 'Evening': 1, 'Morning': 2, 'Night': 3}.get(time_of_day, 1)
        loc_enc  = {'Rural': 0, 'Suburban': 1, 'Urban': 2}.get(location_cat, 2)

    # ── Feature vector — ORDER must match Colab FEATURES list exactly ─────────
    feat = np.array([[
        computed_base, surge_applied, post_discount, km_fare,        # Business logic
        distance_km, dist_x_surge, dist_x_loc, demand_x_dist,        # Distance signals
        demand_ratio, driver_short, demand_cat, demand_x_surge,       # Demand
        short_x_demand, riders_x_short, num_riders, num_drivers,      # Demand cont.
        avg_rating, rides_x_rat, rat_x_loy, past_rides, loyalty_sig,  # Quality
        log_dist, sqrt_dist, t_surge, loc_m, per_km,                  # Transforms + context
        veh_enc, time_enc, loc_enc                                     # Encoded
    ]], dtype=np.float32)

    return feat, distance_km, demand_ratio, t_surge


# ─────────────────────────────────────────────────────────────────────────────
# OFFLINE RULE-BASED FALLBACK
# ─────────────────────────────────────────────────────────────────────────────

def offline_predict(data: dict) -> dict:
    """Rule-based fallback when XGBoost model is not loaded."""
    vehicle     = data.get('vehicle', 'Economy')
    time_       = data.get('time_of_day', 'Afternoon')
    location    = data.get('location_category', 'Urban')
    loyalty     = data.get('loyalty', 'Regular')
    day_type    = data.get('day_type', 'Weekday')
    past_r      = int(data.get('past_rides', 20))

    # Distance
    if all(k in data for k in ['pickup_lat', 'pickup_lon', 'drop_lat', 'drop_lon']):
        dist = round(haversine_km(
            float(data['pickup_lat']), float(data['pickup_lon']),
            float(data['drop_lat']),   float(data['drop_lon'])
        ) * 1.30, 2)
    else:
        dist = float(data.get('distance_km', 10.0))

    per_km  = PER_KM_RATE.get(vehicle, 13)
    base_f  = BASE_FARE.get(vehicle, 30)
    t_surge = TIME_SURGE.get(time_, 1.0)
    loc_m   = LOC_MULT.get(location, 1.0)
    loy_d   = LOYALTY_DISC.get(loyalty, 0.0)
    day_m   = {'Weekday': 1.00, 'Weekend': 1.08, 'Holiday': 1.15}.get(day_type, 1.0)

    km_fare       = dist * per_km
    computed_base = base_f + km_fare
    surge_applied = computed_base * t_surge * loc_m * day_m
    fare_raw      = surge_applied

    ride_disc = next((v for k, v in sorted(RIDE_DISC.items()) if past_r >= k), 0.0)
    total_disc = min(loy_d + ride_disc, 0.15)
    fare_final = round(fare_raw * (1 - total_disc))

    demand_ratio, _, _ = get_demand_ratio(time_, day_type)
    tier = ('Budget' if fare_final <= 200 else
            'Standard' if fare_final <= 400 else
            'Premium' if fare_final <= 600 else 'Luxury')

    return {
        'success'      : True,
        'fare'         : fare_final,
        'fare_raw'     : round(fare_raw),
        'discount_pct' : round(total_disc * 100, 1),
        'total_surge'  : round(t_surge * loc_m * day_m, 2),
        'tier'         : tier,
        'tier_probs'   : {t: (0.75 if t == tier else 0.06)
                          for t in ['Budget', 'Standard', 'Premium', 'Luxury']},
        'source'       : 'rule_based_offline',
        'demand_ratio' : round(demand_ratio, 2),
        'distance_km'  : dist,
        'model_note'   : 'XGBoost model not loaded. Run Colab notebook and add model_artifacts/.',
        'competitor_note': 'Uber/Ola/Rapido/Namma prices are estimated, not real-time.',
    }


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/', methods=['GET'])
def health():
    response = {
        'status'       : 'ok',
        'service'      : 'RideFare India — XGBoost Pricing API v3.0',
        'models_loaded': MODELS_LOADED,
        'model_source' : 'xgboost_model' if MODELS_LOADED else 'rule_based_offline',
        'version'      : '3.0',
        'duration_used': False,
        'distance_used': True,
    }
    if metrics_data:
        response['model_metrics'] = {
            'r2_score'         : metrics_data.get('r2_score'),
            'mae_rupees'       : metrics_data.get('mae'),
            'rmse_rupees'      : metrics_data.get('rmse'),
            'within_15pct'     : f"{metrics_data.get('within_15pct')}%",
            'cv_r2_mean'       : metrics_data.get('cv_r2_mean'),
            'max_shap_pct'     : f"{metrics_data.get('max_shap_pct')}%",
            'n_features'       : metrics_data.get('n_features'),
        }
    return jsonify(response)


@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return '', 204

    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({'success': False, 'error': 'No JSON body'}), 400

        # Minimum required fields
        required = ['vehicle', 'time_of_day']
        for f in required:
            if f not in data:
                return jsonify({'success': False, 'error': f'Missing: {f}'}), 400

        # Use offline fallback if model not loaded
        if not MODELS_LOADED:
            return jsonify(offline_predict(data))

        # Build feature vector
        feat_vec, distance_km, demand_ratio, time_surge = build_features_v3(data)

        # XGBoost prediction
        fare_raw = float(xgb_reg.predict(feat_vec)[0])

        # Apply discounts
        loy_d  = LOYALTY_DISC.get(data.get('loyalty', 'Regular'), 0.0)
        past_r = int(data.get('past_rides', 20))
        ride_d = next((v for k, v in sorted(RIDE_DISC.items()) if past_r >= k), 0.0)
        total_disc = min(loy_d + ride_d, 0.15)
        fare_final = round(fare_raw * (1 - total_disc))

        # Tier classification
        tier = ('Budget'   if fare_final <= 200 else
                'Standard' if fare_final <= 400 else
                'Premium'  if fare_final <= 600 else 'Luxury')

        tier_probs = {t: 0.05 for t in ['Budget', 'Standard', 'Premium', 'Luxury']}
        tier_probs[tier] = 0.75

        # Location multiplier for display
        loc_m   = LOC_MULT.get(data.get('location_category', 'Urban'), 1.0)
        day_m   = {'Weekday': 1.00, 'Weekend': 1.08, 'Holiday': 1.15}.get(
                    data.get('day_type', 'Weekday'), 1.0)
        total_surge = round(time_surge * loc_m * day_m, 2)

        return jsonify({
            'success'         : True,
            'fare'            : fare_final,
            'fare_raw'        : round(fare_raw),
            'discount_pct'    : round(total_disc * 100, 1),
            'total_surge'     : total_surge,
            'tier'            : tier,
            'tier_probs'      : tier_probs,
            'source'          : 'xgboost_model',
            'demand_ratio'    : round(demand_ratio, 2),
            'distance_km'     : round(distance_km, 2),
            'model_note'      : 'Powered by XGBoost trained on real dataset. Duration excluded — distance_km used.',
            'competitor_note' : 'Uber/Ola/Rapido/Namma prices are estimated from public fare structures, not real-time.',
            'metrics'         : {
                'r2_score'    : metrics_data.get('r2_score'),
                'mae'         : metrics_data.get('mae'),
                'within_15pct': metrics_data.get('within_15pct'),
            } if metrics_data else None,
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/features', methods=['POST'])
def debug_features():
    """Debug endpoint — shows all 29 feature values for a given input."""
    try:
        data     = request.get_json(force=True)
        feat_vec, dist, demand, surge = build_features_v3(data)
        names    = feat_names or [f'feature_{i}' for i in range(feat_vec.shape[1])]
        return jsonify({
            'features'     : dict(zip(names, feat_vec[0].tolist())),
            'distance_km'  : round(dist, 2),
            'demand_ratio' : round(demand, 2),
            'time_surge'   : round(surge, 2),
            'n_features'   : len(names),
            'note'         : 'Duration is NOT a feature. Distance_km is used instead.',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  RideFare India — XGBoost Pricing API v3.0")
    print(f"  Models loaded   : {MODELS_LOADED}")
    print(f"  Duration used   : NO (replaced by distance_km)")
    print(f"  GPS supported   : YES (pickup/drop lat/lon)")
    if metrics_data:
        print(f"  R² Score        : {metrics_data.get('r2_score')}")
        print(f"  MAE             : ₹{metrics_data.get('mae')}")
    print("  Running at      : http://localhost:5000")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)
