"""
train.py
--------
Train the activity classifier for Vision Monitor.

Strategy:
  1. Generate high-fidelity synthetic samples of the 17 vision-pose features:
     - Normal Walking/Standing (tall aspect ratio, low lean, normal speed)
     - Normal Sitting (moderate aspect ratio, low height-hip, low speed)
     - Abnormal Sudden Fall (wide aspect ratio, low height-hip, high speed/accel spikes)
     - Abnormal Lying Collapsed (wide aspect ratio, low height-hip, near-zero speed)
     - Abnormal Violence/Erratic motion (erratic speed/accel spikes, joint angle fluctuations)
  2. Split into train and test sets.
  3. Train a GradientBoostingClassifier on the generated features.
  4. Evaluate on held-out test split, print accuracy and classification report.
  5. Save model to activity_model.pkl.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "activity_model.pkl"))
N_FEATURES = 17

def generate_vision_dataset(n_samples=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    X = []
    y = []

    # 1. Normal Walking/Standing (40% of dataset)
    n_walk = int(n_samples * 0.4)
    for _ in range(n_walk):
        aspect_ratio = rng.uniform(0.35, 0.65)
        speed = rng.uniform(0.5, 3.5)
        vel_x = rng.uniform(-speed, speed)
        vel_y = np.sqrt(max(0, speed**2 - vel_x**2)) * rng.choice([-1, 1])
        accel = rng.uniform(-0.8, 0.8)
        speed_5 = speed + rng.uniform(-0.3, 0.3)
        speed_30 = speed + rng.uniform(-0.5, 0.5)
        area_change = rng.uniform(-0.08, 0.08)
        head_hip_dist = rng.uniform(0.45, 0.58)
        shoulder_angle = rng.uniform(0.01, 0.08)
        l_elbow = rng.uniform(0.2, 0.7)
        r_elbow = rng.uniform(0.2, 0.7)
        l_knee = rng.uniform(0.3, 0.8)
        r_knee = rng.uniform(0.3, 0.8)
        torso_lean = rng.uniform(0.01, 0.22)
        kp_vis = rng.uniform(0.7, 0.95)
        symmetry = rng.uniform(0.01, 0.08)

        X.append([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow, r_elbow, l_knee, r_knee,
            torso_lean, kp_vis, symmetry
        ])
        y.append(0)

    # 2. Normal Sitting/Resting (30% of dataset)
    n_sit = int(n_samples * 0.3)
    for _ in range(n_sit):
        aspect_ratio = rng.uniform(0.55, 0.85)
        speed = rng.uniform(0.0, 0.8)
        vel_x = rng.uniform(-speed, speed)
        vel_y = np.sqrt(max(0, speed**2 - vel_x**2)) * rng.choice([-1, 1])
        accel = rng.uniform(-0.2, 0.2)
        speed_5 = speed + rng.uniform(-0.1, 0.1)
        speed_30 = speed + rng.uniform(-0.2, 0.2)
        area_change = rng.uniform(-0.02, 0.02)
        head_hip_dist = rng.uniform(0.32, 0.46)
        shoulder_angle = rng.uniform(0.02, 0.12)
        l_elbow = rng.uniform(0.3, 0.8)
        r_elbow = rng.uniform(0.3, 0.8)
        l_knee = rng.uniform(0.2, 0.6)
        r_knee = rng.uniform(0.2, 0.6)
        torso_lean = rng.uniform(0.02, 0.28)
        kp_vis = rng.uniform(0.65, 0.9)
        symmetry = rng.uniform(0.02, 0.1)

        X.append([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow, r_elbow, l_knee, r_knee,
            torso_lean, kp_vis, symmetry
        ])
        y.append(0)

    # 3. Abnormal: Sudden Fall (10% of dataset)
    n_fall = int(n_samples * 0.1)
    for _ in range(n_fall):
        aspect_ratio = rng.uniform(1.2, 2.5)
        speed = rng.uniform(7.0, 22.0)
        vel_x = rng.uniform(-speed, speed)
        vel_y = np.sqrt(max(0, speed**2 - vel_x**2)) * rng.choice([-1, 1])
        accel = rng.uniform(4.0, 12.0)
        speed_5 = speed * rng.uniform(0.6, 0.9)
        speed_30 = speed * rng.uniform(0.3, 0.6)
        area_change = rng.uniform(0.2, 0.8)
        head_hip_dist = rng.uniform(0.1, 0.3)
        shoulder_angle = rng.uniform(0.15, 0.6)
        l_elbow = rng.uniform(0.1, 0.9)
        r_elbow = rng.uniform(0.1, 0.9)
        l_knee = rng.uniform(0.1, 0.9)
        r_knee = rng.uniform(0.1, 0.9)
        torso_lean = rng.uniform(0.6, 1.4)
        kp_vis = rng.uniform(0.5, 0.85)
        symmetry = rng.uniform(0.1, 0.5)

        X.append([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow, r_elbow, l_knee, r_knee,
            torso_lean, kp_vis, symmetry
        ])
        y.append(1)

    # 4. Abnormal: Lying Still/Collapsed (10% of dataset)
    n_collapse = int(n_samples * 0.1)
    for _ in range(n_collapse):
        aspect_ratio = rng.uniform(1.3, 2.6)
        speed = rng.uniform(0.0, 0.5)
        vel_x = rng.uniform(-speed, speed)
        vel_y = np.sqrt(max(0, speed**2 - vel_x**2)) * rng.choice([-1, 1])
        accel = rng.uniform(-0.2, 0.2)
        speed_5 = rng.uniform(0.0, 1.0)
        speed_30 = rng.uniform(0.5, 3.0)
        area_change = rng.uniform(-0.05, 0.05)
        head_hip_dist = rng.uniform(0.1, 0.28)
        shoulder_angle = rng.uniform(0.2, 0.7)
        l_elbow = rng.uniform(0.2, 0.9)
        r_elbow = rng.uniform(0.2, 0.9)
        l_knee = rng.uniform(0.2, 0.9)
        r_knee = rng.uniform(0.2, 0.9)
        torso_lean = rng.uniform(0.65, 1.5)
        kp_vis = rng.uniform(0.5, 0.8)
        symmetry = rng.uniform(0.15, 0.6)

        X.append([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow, r_elbow, l_knee, r_knee,
            torso_lean, kp_vis, symmetry
        ])
        y.append(1)

    # 5. Abnormal: Violence / Erratic Movement (10% of dataset)
    n_viol = int(n_samples * 0.1)
    for _ in range(n_viol):
        aspect_ratio = rng.uniform(0.35, 0.85)
        speed = rng.uniform(12.0, 32.0)
        vel_x = rng.uniform(-speed, speed)
        vel_y = np.sqrt(max(0, speed**2 - vel_x**2)) * rng.choice([-1, 1])
        accel = rng.uniform(4.0, 15.0)
        speed_5 = speed * rng.uniform(0.8, 1.2)
        speed_30 = speed * rng.uniform(0.5, 1.0)
        area_change = rng.uniform(-0.3, 0.3)
        head_hip_dist = rng.uniform(0.25, 0.48)
        shoulder_angle = rng.uniform(0.08, 0.3)
        l_elbow = rng.uniform(0.1, 0.9)
        r_elbow = rng.uniform(0.1, 0.9)
        l_knee = rng.uniform(0.2, 0.9)
        r_knee = rng.uniform(0.2, 0.9)
        torso_lean = rng.uniform(0.35, 0.8)
        kp_vis = rng.uniform(0.6, 0.9)
        symmetry = rng.uniform(0.05, 0.25)

        X.append([
            aspect_ratio, vel_x, vel_y, speed, accel,
            speed_5, speed_30, area_change,
            head_hip_dist, shoulder_angle,
            l_elbow, r_elbow, l_knee, r_knee,
            torso_lean, kp_vis, symmetry
        ])
        y.append(1)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def train():
    print("=" * 60)
    print("  Vision Monitor - High Precision Classifier Training")
    print("=" * 60)

    # 1. Generate Dataset
    print("\nGenerating vision-pose synthetic dataset...")
    X, y = generate_vision_dataset(n_samples=8000)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Dataset generated: train={len(y_train)}, test={len(y_test)}")
    print(f"  Normal (train): {(y_train==0).sum()}  "
          f"Abnormal (train): {(y_train==1).sum()}")

    # 2. Build Pipeline
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(
            n_estimators    = 200,
            max_depth       = 5,
            learning_rate   = 0.08,
            subsample       = 0.85,
            min_samples_leaf= 8,
            random_state    = 42
        ))
    ])

    # 3. Cross-validation
    print("\nRunning 5-fold cross-validation...")
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5,
                                scoring="f1", n_jobs=-1)
    print(f"  F1 scores: {cv_scores.round(3)}")
    print(f"  Mean F1:   {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")

    # 4. Fit Final Model
    print("\nFitting final GradientBoosting model...")
    clf.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = clf.predict(X_test)
    print("\n=== Test Set Results ===")
    print(classification_report(y_test, y_pred,
                                 target_names=["Normal", "Abnormal"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    acc = (y_pred == y_test).mean()
    print(f"\nTest accuracy: {acc*100:.1f}%")

    # 6. Save
    joblib.dump(clf, MODEL_PATH)
    print(f"\n[OK] Model saved to {MODEL_PATH}")
    print("  Restart app.py to use the new model.")

if __name__ == "__main__":
    train()
