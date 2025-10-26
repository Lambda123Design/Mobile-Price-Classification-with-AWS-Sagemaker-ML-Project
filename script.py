from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import sklearn
import joblib
import argparse
import os
import numpy as np
import pandas as pd
import json


# Required for SageMaker inference
def model_fn(model_dir):
    """Load the model from the model_dir"""
    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)
    return model

def input_fn(request_body, request_content_type):
    """Deserialize request body into a numpy array"""
    if request_content_type == "application/json":
        data = json.loads(request_body)
        return np.array(data)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Run prediction on the input data using the model"""
    return model.predict(input_data)

def output_fn(prediction, content_type):
    """Serialize the prediction output"""
    if content_type == "application/json":
        return json.dumps(prediction.tolist())
    else:
        raise ValueError(f"Unsupported content type: {content_type}")


# Training logic
if __name__ == "__main__":
    print("[INFO] Extracting arguments")
    parser = argparse.ArgumentParser()

    # Hyperparameters
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--random_state", type=int, default=0)

    # SageMaker environment variables
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--train-file", type=str, default="train-V-1.csv")
    parser.add_argument("--test-file", type=str, default="test-V-1.csv")

    args, _ = parser.parse_known_args()

    print("SKLearn Version:", sklearn.__version__)
    print("Joblib Version:", joblib.__version__)

    print("[INFO] Reading training and testing data")
    train_df = pd.read_csv(os.path.join(args.train, args.train_file))
    test_df = pd.read_csv(os.path.join(args.test, args.test_file))

    features = list(train_df.columns)
    label = features.pop(-1)

    X_train = train_df[features]
    y_train = train_df[label]

    X_test = test_df[features]
    y_test = test_df[label]

    print("\n[INFO] Column order:")
    print(features)
    print("Label column is:", label)

    print("\n[INFO] Data shapes:")
    print("Training Features:", X_train.shape)
    print("Training Labels:", y_train.shape)
    print("Testing Features:", X_test.shape)
    print("Testing Labels:", y_test.shape)

    print("\n[INFO] Training RandomForest model...")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        verbose=2,
        n_jobs=1
    )
    model.fit(X_train, y_train)

    # Save the model
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(model, model_path)
    print("[INFO] Model saved at", model_path)

    # Evaluate on test set
    print("\n[INFO] Evaluating model...")
    y_pred_test = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_rep = classification_report(y_test, y_pred_test)

    print("Total Test Rows:", X_test.shape[0])
    print("[TEST] Accuracy:", test_acc)
    print("[TEST] Classification Report:")
    print(test_rep)
