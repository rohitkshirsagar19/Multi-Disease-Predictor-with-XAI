import os
import yaml
import argparse
import mlflow
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from mlflow.models import infer_signature


def read_param(config_path):
    print("Loading configuration...")
    print(f"Reading configuration from: {config_path}")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path) as yaml_file:
        config = yaml.safe_load(yaml_file)
    print("Configuration loaded successfully.")
    return config


def load_and_validate_data(data_path):
    print(f"Reading dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path, sep=',', encoding='utf-8')
    print(f"Data loaded successfully with shape: {df.shape}")
    
    print(f"Dataset Info:")
    print(f"  Rows: {df.shape[0]}")
    print(f"  Columns: {df.shape[1]}")
    print(f"  Features: {list(df.columns)}")
    
    missing = df.isnull().sum().sum()
    if missing > 0:
        print(f"Warning: Dataset contains {missing} missing values")
    else:
        print("No missing values detected")
    
    return df


def prepare_features_target(df, target_column='Dataset'):
    print(f"Preparing features and target variable...")
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")
    
    features = df.drop(columns=[target_column], axis=1)
    target = df[target_column]
    
    print(f"  Feature columns: {list(features.columns)}")
    print(f"  Target distribution:")
    print(target.value_counts())
    
    return features, target


def train_and_evaluate(config_path):
    config = read_param(config_path)
    
    print("\nExtracting parameters...")
    random_state = config['base']['random_state']
    split_ratio = config['base']['split_ratio']
    model_dir = config['LiverDisease']['model_path']
    data_path = config['data_source']['LiverDisease']
    rf_params = config['LiverDisease']['RandomForestClassifier']['params']
    
    print(f"  Random State: {random_state}")
    print(f"  Test Split Ratio: {split_ratio}")
    print(f"  Model Directory: {model_dir}")
    
    df = load_and_validate_data(data_path)
    features, target = prepare_features_target(df)
    
    print(f"\nSplitting data (test size = {split_ratio})...")
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=split_ratio,
        random_state=random_state,
        stratify=target
    )
    print(f"Data split complete:")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Train class distribution: {y_train.value_counts().to_dict()}")
    print(f"  Test class distribution: {y_test.value_counts().to_dict()}")
    
    print(f"\nInitializing Random Forest Classifier...")
    print(f"  Parameters: {rf_params}")
    
    rf = RandomForestClassifier(
        n_estimators=rf_params['n_estimators'],
        random_state=random_state
    )
    
    print("\nTraining model...")
    rf.fit(X_train, y_train)
    print("Model training complete.")
    
    feature_importance = pd.DataFrame({
        'feature': features.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    print(f"\nTop 5 Feature Importances:")
    print(feature_importance.head())
    
    print("\nGenerating predictions...")
    y_pred_train = rf.predict(X_train)
    y_pred_test = rf.predict(X_test)
    
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    test_precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
    test_recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
    test_f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
    
    print("\nModel Performance Metrics:")
    print(f"  Training Accuracy: {train_accuracy:.4f}")
    print(f"  Test Accuracy: {test_accuracy:.4f}")
    print(f"  Test Precision (weighted): {test_precision:.4f}")
    print(f"  Test Recall (weighted): {test_recall:.4f}")
    print(f"  Test F1 Score (weighted): {test_f1:.4f}")
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_test)
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_test))
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        print(f"\nCreated model directory: {model_dir}")
    else:
        print(f"\nModel directory already exists: {model_dir}")
    
    model_path = os.path.join(model_dir, 'model.pkl')
    print(f"Saving model to: {model_path}")
    joblib.dump(rf, model_path)
    print("Model saved successfully.")
    
    feature_importance_path = os.path.join(model_dir, 'feature_importance.csv')
    feature_importance.to_csv(feature_importance_path, index=False)
    print(f"Feature importance saved to: {feature_importance_path}")
    
    print("\nSetting up MLflow...")
    mlflow_config = config['LiverDisease']['mlflow_config']
    experiment_name = mlflow_config['experiment_name']
    run_name = mlflow_config['run_name']
    remote_uri = mlflow_config['remote_server_uri']
    
    print(f"  Tracking URI: {remote_uri}")
    print(f"  Experiment Name: {experiment_name}")
    print(f"  Run Name: {run_name}")
    
    mlflow.set_tracking_uri(remote_uri)
    
    try:
        mlflow.set_experiment(experiment_name)
        print("MLflow experiment set successfully.")
    except Exception as e:
        print(f"Warning: Failed to set experiment: {e}")
    
    print("\nStarting MLflow run...")
    try:
        with mlflow.start_run(run_name=run_name):
            print("Logging parameters...")
            mlflow.log_params({
                'random_state': random_state,
                'split_ratio': split_ratio,
                **rf_params
            })
            
            print("Logging metrics...")
            mlflow.log_metrics({
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'precision': test_precision,
                'recall': test_recall,
                'f1_score': test_f1
            })
            
            for idx, row in feature_importance.head(5).iterrows():
                mlflow.log_metric(f"importance_{row['feature']}", row['importance'])
            
            print("Logging model artifact to MLflow...")
            mlflow.log_artifact(model_path, artifact_path="model")
            mlflow.log_artifact(feature_importance_path, artifact_path="analysis")
            
            print("Logging model for registry with signature...")
            signature = infer_signature(X_train, rf.predict(X_train))
            input_example = X_test.head(5)
            
            mlflow.sklearn.log_model(
                sk_model=rf,
                artifact_path="random_forest_model",
                signature=signature,
                input_example=input_example,
                registered_model_name="LiverDiseaseRandomForest"
            )
            
            print("MLflow logging complete.")
            
    except Exception as e:
        print(f"MLflow run failed: {e}")
        print("Training completed but MLflow logging failed.")
        return
    
    print("\nTraining and evaluation pipeline completed successfully.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train and evaluate a Random Forest model for Liver Disease prediction.'
    )
    parser.add_argument(
        '--config',
        default='params.yaml',
        type=str,
        help='Path to the configuration file (default: params.yaml)'
    )
    args = parser.parse_args()
    
    try:
        train_and_evaluate(args.config)
    except Exception as e:
        print(f"\nError occurred: {e}")
        raise
