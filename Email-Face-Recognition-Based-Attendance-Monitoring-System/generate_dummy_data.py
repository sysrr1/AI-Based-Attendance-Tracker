import sqlite3
import random
import datetime
import pandas as pd
from core import Config, DBManager

def generate_data():
    conn = sqlite3.connect(Config.DB_FILE)
    cursor = conn.cursor()
    
    print("🚀 Generating Dummy Data...")
    
    # 1. Create Students
    students = [
        (101, "Aarav Sharma"),
        (102, "Vihaan Singh"),
        (103, "Aditya Verma"),
        (104, "Diya Patel"),
        (105, "Ananya Gupta"),
        (106, "Rohan Kumar"),
        (107, "Ishaan Reddy"),
        (108, "Sanya Malhotra"),
        (109, "Arjun Das"),
        (110, "Zara Khan") # The 'At Risk' student
    ]
    
    cursor.executemany("INSERT OR IGNORE INTO students (id, name) VALUES (?, ?)", students)
    print(f"✅ Added {len(students)} students.")
    
    # 2. Generate Attendance for last 14 days
    records = []
    
    start_date = datetime.date.today() - datetime.timedelta(days=14)
    
    for day_offset in range(15):
        current_date = start_date + datetime.timedelta(days=day_offset)
        date_str = current_date.strftime('%d-%m-%Y')
        
        # Skip Sundays
        if current_date.weekday() == 6: continue
        
        # Determine who is present today
        for s_id, name in students:
            # Random attendance probability
            # Zara (110) has low attendance (40%)
            # Others have high attendance (90%)
            prob = 0.4 if s_id == 110 else 0.9
            
            if random.random() < prob:
                # Generate random time between 09:00 and 10:00
                hour = 9
                minute = random.randint(0, 59)
                time_str = f"{hour:02d}:{minute:02d}:{random.randint(0,59):02d}"
                
                # Confidence & Liveness (High quality)
                conf = random.uniform(0.85, 0.99)
                live = random.uniform(0.90, 0.99)
                
                records.append((s_id, name, date_str, time_str, conf, live))
                
    # Insert Attendance
    cursor.executemany("""
        INSERT INTO attendance (id, name, date, time, confidence, liveness_score) 
        VALUES (?, ?, ?, ?, ?, ?)
    """, records)
    
    conn.commit()
    conn.close()
    print(f"✅ Generated {len(records)} attendance records.")
    print("🎉 Data injection complete! Refresh your dashboard.")

if __name__ == "__main__":
    generate_data()
