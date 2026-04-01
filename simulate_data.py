"""
Data Simulation Script for Crowd Prediction ML Model
Generates 10,000 rows of synthetic temple booking data with realistic crowd patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Festival dates for 2024-2026 (major Hindu festivals that drive higher footfall)
FESTIVAL_DATES = {
    # 2024
    '2024-03-08': 'Maha Shivaratri',
    '2024-03-29': 'Gudi Padwa',
    '2024-04-21': 'Ram Navami',
    '2024-04-17': 'Mahavir Jayanti',
    '2024-05-23': 'Buddha Purnima',
    '2024-08-15': 'Janmashtami',
    '2024-09-16': 'Ganesh Chaturthi',
    '2024-10-02': 'Gandhi Jayanti',
    '2024-10-12': 'Dussehra',
    '2024-11-01': 'Diwali',
    '2024-11-15': 'Guru Nanak Jayanti',
    '2024-12-25': 'Christmas',
    
    # 2025
    '2025-03-14': 'Holi',
    '2025-03-17': 'Gudi Padwa',
    '2025-04-10': 'Ram Navami',
    '2025-05-12': 'Buddha Purnima',
    '2025-08-16': 'Janmashtami',
    '2025-09-07': 'Ganesh Chaturthi',
    '2025-09-27': 'Dussehra',
    '2025-10-20': 'Diwali',
    '2025-11-05': 'Guru Nanak Jayanti',
    
    # 2026
    '2026-03-06': 'Holi',
    '2026-03-09': 'Gudi Padwa',
    '2026-03-30': 'Ram Navami',
    '2026-05-02': 'Buddha Purnima',
    '2026-08-08': 'Janmashtami',
    '2026-08-28': 'Ganesh Chaturthi',
    '2026-10-02': 'Dussehra',
    '2026-10-25': 'Diwali',
    '2026-11-24': 'Guru Nanak Jayanti',
}

# Ekadashi dates (lunar calendar - simplified for 2025)
EKADASHI_DATES = {
    '2025-01-02', '2025-01-17',
    '2025-02-02', '2025-02-16',
    '2025-03-03', '2025-03-17',
    '2025-04-01', '2025-04-16',
    '2025-05-01', '2025-05-16',
    '2025-06-01', '2025-06-14',
    '2025-07-01', '2025-07-14',
    '2025-08-02', '2025-08-16',
    '2025-09-01', '2025-09-14',
    '2025-10-02', '2025-10-16',
    '2025-11-01', '2025-11-15',
    '2025-12-01', '2025-12-15',
}

# Purnima (Full Moon) dates - simplified
PURNIMA_DATES = {
    '2025-01-13', '2025-02-12', '2025-03-14', '2025-04-13',
    '2025-05-12', '2025-06-11', '2025-07-10', '2025-08-09',
    '2025-09-07', '2025-10-07', '2025-11-05', '2025-12-05',
}

# 5 different temples in the system
TEMPLES = {
    'temple_001': 'Kashi Vishwanath',
    'temple_002': 'Tirupati Balaji',
    'temple_003': 'Shirdi Saibaba',
    'temple_004': 'Varanasi Annapurna',
    'temple_005': 'Ujjain Mahakaleshwar',
}

def is_festival_day(date_str):
    """Check if date is a festival, Ekadashi, or Purnima"""
    if date_str in FESTIVAL_DATES or date_str in EKADASHI_DATES or date_str in PURNIMA_DATES:
        return True
    return False

def get_crowd_level(row):
    """
    Determine crowd level based on realistic patterns:
    HIGH: Festivals, weekends, morning (6-9am), evening (5-8pm)
    MEDIUM: Weekday mornings, weekend afternoons
    LOW: Weekday afternoons (12-4pm), late evening
    """
    
    # Base crowd multiplier
    crowd_score = 0.5
    
    # Festival boost - significantly increases crowd
    if row['is_festival']:
        crowd_score += 0.4
    
    # Weekend boost
    if row['is_weekend']:
        crowd_score += 0.25
    
    # Peak morning hours (6-9AM) - very busy
    if 6 <= row['slot_hour'] < 9:
        crowd_score += 0.3
    
    # Evening peak hours (5-8PM) - very busy
    elif 17 <= row['slot_hour'] < 20:
        crowd_score += 0.3
    
    # Late morning (9AM-12PM) - moderately busy
    elif 9 <= row['slot_hour'] < 12:
        crowd_score += 0.15
    
    # Afternoon (12PM-5PM) - low on weekdays, moderate on weekends
    elif 12 <= row['slot_hour'] < 17:
        if not row['is_weekend']:
            crowd_score -= 0.15  # Reduce for weekdays
    
    # Late evening (8PM-10PM) - reducing
    elif 20 <= row['slot_hour'] < 22:
        crowd_score -= 0.1
    
    # Early morning before 6AM - low
    elif row['slot_hour'] < 6:
        crowd_score -= 0.2
    
    # Add some randomness (weather, special events, etc.)
    crowd_score += np.random.normal(0, 0.05)
    
    # Clamp score between 0 and 1
    crowd_score = max(0, min(1, crowd_score))
    
    # Define thresholds
    if crowd_score < 0.33:
        return 'low'
    elif crowd_score < 0.67:
        return 'medium'
    else:
        return 'high'

def generate_synthetic_data(num_rows=10000):
    """
    Generate synthetic temple booking data for ML training
    
    Args:
        num_rows: Number of records to generate (default: 10,000)
    
    Returns:
        pandas DataFrame with columns: 
        date, day_of_week, month, is_festival, is_weekend, temple_id, 
        slot_hour, people_count, crowd_level
    """
    
    print(f"Generating {num_rows} synthetic booking records...")
    
    data = []
    
    # Use dates from Jan 2025 to Dec 2025 for realistic data
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 12, 31)
    total_days = (end_date - start_date).days
    
    for _ in range(num_rows):
        # Random date within the year
        random_days = np.random.randint(0, total_days + 1)
        date_obj = start_date + timedelta(days=random_days)
        date_str = date_obj.strftime('%Y-%m-%d')
        
        # Date features
        day_of_week = date_obj.weekday()  # Monday=0, Sunday=6
        month = date_obj.month
        is_weekend = 1 if day_of_week >= 5 else 0  # Saturday=5, Sunday=6
        is_festival = 1 if is_festival_day(date_str) else 0
        
        # Random temple
        temple_id = np.random.choice(list(TEMPLES.keys()))
        
        # Slot hour from 6 to 22 (6 AM to 10 PM)
        slot_hour = np.random.randint(6, 23)
        
        # Record with basic info
        record = {
            'date': date_str,
            'day_of_week': day_of_week,
            'month': month,
            'is_festival': is_festival,
            'is_weekend': is_weekend,
            'temple_id': temple_id,
            'slot_hour': slot_hour,
        }
        
        # Determine crowd level with realistic patterns
        crowd_level = get_crowd_level(record)
        record['crowd_level'] = crowd_level
        
        # Generate people_count based on crowd level
        if crowd_level == 'low':
            people_count = np.random.randint(1, 20)
        elif crowd_level == 'medium':
            people_count = np.random.randint(20, 80)
        else:  # high
            people_count = np.random.randint(80, 250)
        
        record['people_count'] = people_count
        
        data.append(record)
    
    df = pd.DataFrame(data)
    
    # Print statistics
    print(f"\n✓ Generated {len(df)} records")
    print(f"\nCrowd Level Distribution:")
    print(df['crowd_level'].value_counts())
    print(f"\nFestival Days Distribution:")
    print(f"  Festival Days: {df['is_festival'].sum()}")
    print(f"  Weekends: {df['is_weekend'].sum()}")
    print(f"\nPeople Count Statistics:")
    print(df['people_count'].describe())
    
    return df

def main():
    """Main entry point - generate and save synthetic data"""
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Generate synthetic data
    df = generate_synthetic_data(num_rows=10000)
    
    # Save to CSV
    output_path = 'data/training_data.csv'
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Data saved to: {output_path}")
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Show sample records
    print(f"\nSample Records:")
    print(df.head(10))

if __name__ == '__main__':
    main()
