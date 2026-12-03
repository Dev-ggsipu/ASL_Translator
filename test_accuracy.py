import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import time
import pandas as pd
from datetime import datetime
import os
import json
import matplotlib.pyplot as plt

class ASLAccuracyTester:
    def __init__(self, model_path, label_encoder_path, scaler_path=None):
        """Initialize the ASL Accuracy Tester"""
        print(f"🔄 Loading model from: {model_path}")
        self.model = tf.keras.models.load_model(model_path)
        
        print(f"🔄 Loading label encoder from: {label_encoder_path}")
        with open(label_encoder_path, 'rb') as f:
            self.label_encoder = pickle.load(f)
            
        self.scaler = None
        if scaler_path and os.path.exists(scaler_path):
            print(f"🔄 Loading scaler from: {scaler_path}")
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
        else:
            print("⚠ No scaler found - proceeding without feature scaling")
        
        # MediaPipe setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # ASL Alphabet
        self.asl_alphabet = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        
        # Results storage
        self.detailed_results = []
        
        print("✅ ASL Accuracy Tester initialized successfully!")
        print(f"   Model classes: {len(self.label_encoder.classes_)}")
        print(f"   Available letters: {list(self.label_encoder.classes_)}")
    
    def extract_hand_landmarks(self, frame):
        """Extract hand landmarks using MediaPipe"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]  # Take first hand
            landmarks = []
            
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])
            
            return np.array(landmarks)
        
        return None
    
    def predict_letter(self, frame, confidence_threshold=0.7):
        """Predict ASL letter from frame"""
        landmarks = self.extract_hand_landmarks(frame)
        
        if landmarks is None or len(landmarks) != 42:
            return None, 0.0
        
        features = landmarks.reshape(1, -1)
        
        if self.scaler:
            features = self.scaler.transform(features)
        
        predictions = self.model.predict(features, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        if confidence >= confidence_threshold:
            predicted_letter = self.label_encoder.classes_[predicted_class_idx]
            return predicted_letter, confidence
        
        return None, confidence
    
    def test_single_letter_interactive(self, target_letter, num_attempts=10, confidence_threshold=0.7):
        """Test a single letter interactively"""
        print(f"\n🔤 Testing letter: {target_letter}")
        print(f"📋 Please show the ASL sign for '{target_letter}' {num_attempts} times")
        print("🎥 Press SPACE to capture each attempt, 'q' to quit early")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return []
        
        attempts = []
        attempt_count = 0
        
        while attempt_count < num_attempts:
            ret, frame = cap.read()
            if not ret:
                continue
            
            frame = cv2.flip(frame, 1)
            
            # Draw landmarks for feedback
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            
            cv2.putText(frame, f"Letter: {target_letter} | Attempt: {attempt_count+1}/{num_attempts}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            predicted_letter, confidence = self.predict_letter(frame, confidence_threshold)
            if predicted_letter:
                color = (0, 255, 0) if predicted_letter == target_letter else (0, 0, 255)
                cv2.putText(frame, f"Prediction: {predicted_letter} ({confidence:.2f})", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            cv2.imshow('ASL Accuracy Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):  # capture
                predicted_letter, confidence = self.predict_letter(frame, confidence_threshold)
                
                result = {
                    'target': target_letter,
                    'predicted': predicted_letter,
                    'confidence': confidence,
                    'correct': predicted_letter == target_letter if predicted_letter else False,
                    'timestamp': datetime.now().isoformat()
                }
                
                attempts.append(result)
                attempt_count += 1
                print(f"  Attempt {attempt_count}: {predicted_letter} ({confidence:.3f}) {'✅' if result['correct'] else '❌'}")
                time.sleep(0.5)
            
            elif key == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return attempts
    
    def test_all_letters_interactive(self, attempts_per_letter=5, confidence_threshold=0.7):
        """Test all letters interactively"""
        print("🧪 Starting comprehensive accuracy test")
        
        all_results = []
        for letter in sorted(self.label_encoder.classes_):
            letter_results = self.test_single_letter_interactive(
                letter, attempts_per_letter, confidence_threshold
            )
            all_results.extend(letter_results)
        
        self.detailed_results = all_results
        return all_results

def main():
    print("🤖 ASL Model Accuracy Tester")
    print("="*50)
    
    model_files = {
        'improved_asl_model.h5': 'improved_label_encoder.pkl',
        'best_model.h5': 'improved_label_encoder.pkl', 
        'asl_model.h5': 'label_encoder.pkl'
    }
    
    model_path = None
    encoder_path = None
    
    for model_file, encoder_file in model_files.items():
        if os.path.exists(model_file) and os.path.exists(encoder_file):
            model_path = model_file
            encoder_path = encoder_file
            break
    
    if not model_path:
        print("❌ No valid model files found!")
        return
    
    scaler_path = 'feature_scaler.pkl' if os.path.exists('feature_scaler.pkl') else None
    
    tester = ASLAccuracyTester(model_path, encoder_path, scaler_path)
    
    attempts_per_letter = int(input("Attempts per letter (default 5): ") or 5)
    confidence_threshold = float(input("Confidence threshold (default 0.7): ") or 0.7)
    
    print("\n🚀 Starting accuracy test...")
    tester.test_all_letters_interactive(attempts_per_letter, confidence_threshold)
    print("\n🎉 Accuracy testing complete!")

if __name__ == "__main__":
    main()
