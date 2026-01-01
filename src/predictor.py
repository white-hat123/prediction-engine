"""
Prediction Engine Module

This module contains classes for various prediction tasks including
event prediction and time series forecasting.
"""

from typing import List, Dict, Tuple, Any, Optional
from abc import ABC, abstractmethod
from datetime import datetime
import json


class PredictionEngine(ABC):
    """
    Abstract base class for prediction engines.
    
    This class defines the interface for all prediction implementations.
    """
    
    def __init__(self, model_name: str):
        """
        Initialize the prediction engine.
        
        Args:
            model_name: Name of the prediction model
        """
        self.model_name = model_name
        self.created_at = datetime.utcnow()
        self.is_trained = False
    
    @abstractmethod
    def train(self, data: List[Dict[str, Any]]) -> None:
        """
        Train the prediction model.
        
        Args:
            data: Training data for the model
        """
        pass
    
    @abstractmethod
    def predict(self, input_data: Dict[str, Any]) -> Any:
        """
        Make a prediction based on input data.
        
        Args:
            input_data: Input data for prediction
            
        Returns:
            Prediction result
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            "model_name": self.model_name,
            "created_at": self.created_at.isoformat(),
            "is_trained": self.is_trained
        }


class EventPredictor(PredictionEngine):
    """
    Predictor for discrete event prediction.
    
    This class predicts the likelihood of specific events occurring
    based on historical event data.
    """
    
    def __init__(self, model_name: str = "EventPredictor"):
        """
        Initialize the event predictor.
        
        Args:
            model_name: Name of the event prediction model
        """
        super().__init__(model_name)
        self.event_frequencies: Dict[str, int] = {}
        self.total_events: int = 0
        self.event_probabilities: Dict[str, float] = {}
    
    def train(self, data: List[Dict[str, Any]]) -> None:
        """
        Train the event predictor with historical events.
        
        Args:
            data: List of event dictionaries with 'event' key
        """
        self.event_frequencies.clear()
        self.total_events = 0
        
        for item in data:
            if "event" in item:
                event = item["event"]
                self.event_frequencies[event] = self.event_frequencies.get(event, 0) + 1
                self.total_events += 1
        
        # Calculate probabilities
        if self.total_events > 0:
            self.event_probabilities = {
                event: count / self.total_events
                for event, count in self.event_frequencies.items()
            }
        
        self.is_trained = True
    
    def predict(self, input_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Predict the probability of various events.
        
        Args:
            input_data: Input data (currently used for compatibility)
            
        Returns:
            Dictionary mapping events to their predicted probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.event_probabilities.copy()
    
    def get_most_likely_event(self) -> Optional[Tuple[str, float]]:
        """
        Get the most likely event and its probability.
        
        Returns:
            Tuple of (event, probability) or None if no events
        """
        if not self.event_probabilities:
            return None
        
        most_likely = max(self.event_probabilities.items(), key=lambda x: x[1])
        return most_likely


class TimeSeriesPredictor(PredictionEngine):
    """
    Predictor for time series forecasting.
    
    This class predicts future values in a time series based on
    historical time series data.
    """
    
    def __init__(self, model_name: str = "TimeSeriesPredictor", window_size: int = 5):
        """
        Initialize the time series predictor.
        
        Args:
            model_name: Name of the time series prediction model
            window_size: Number of historical points to use for prediction
        """
        super().__init__(model_name)
        self.window_size = window_size
        self.time_series_data: List[float] = []
        self.mean_value: Optional[float] = None
        self.std_value: Optional[float] = None
    
    def train(self, data: List[Dict[str, Any]]) -> None:
        """
        Train the time series predictor with historical data.
        
        Args:
            data: List of data points with 'value' or 'timestamp'/'value' keys
        """
        self.time_series_data.clear()
        
        for item in data:
            if isinstance(item, (int, float)):
                self.time_series_data.append(float(item))
            elif isinstance(item, dict) and "value" in item:
                self.time_series_data.append(float(item["value"]))
        
        if len(self.time_series_data) > 0:
            # Calculate statistics
            self.mean_value = sum(self.time_series_data) / len(self.time_series_data)
            
            # Calculate standard deviation
            variance = sum((x - self.mean_value) ** 2 for x in self.time_series_data) / len(self.time_series_data)
            self.std_value = variance ** 0.5
        
        self.is_trained = True
    
    def predict(self, input_data: Optional[Dict[str, Any]] = None, steps_ahead: int = 1) -> List[float]:
        """
        Predict future values in the time series.
        
        Args:
            input_data: Optional input data (for compatibility)
            steps_ahead: Number of steps to predict ahead
            
        Returns:
            List of predicted values
        """
        if not self.is_trained or not self.time_series_data:
            raise ValueError("Model must be trained before making predictions")
        
        predictions = []
        
        if len(self.time_series_data) < self.window_size:
            # Use simple average if not enough data
            avg_value = self.mean_value or 0
            predictions = [avg_value] * steps_ahead
        else:
            # Simple moving average prediction
            recent_window = self.time_series_data[-self.window_size:]
            avg_window = sum(recent_window) / len(recent_window)
            
            # Predict by extrapolating the trend
            for i in range(steps_ahead):
                predictions.append(avg_window)
        
        return predictions
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the trained time series.
        
        Returns:
            Dictionary containing time series statistics
        """
        if not self.is_trained or not self.time_series_data:
            return {"error": "No data available"}
        
        return {
            "data_points": len(self.time_series_data),
            "mean": self.mean_value,
            "std_dev": self.std_value,
            "min": min(self.time_series_data),
            "max": max(self.time_series_data),
            "window_size": self.window_size
        }
