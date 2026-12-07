"""
PARK-ALERT Database Cleaner
Resets the Live, Unpaid, Paid, and Unreadable dashboards to 0 violations.
Preserves registered vehicles and officer accounts.
"""
import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "database", "no_parking.db")

def reset_violations():
    if not os.path.exists(DB_PATH):
        print(f"Error: Database not found at {DB_PATH}")
        return

    with sqlite3.connect(DB_PATH) as conn:
        # Clear violations and alerts
        v_deleted = conn.execute("DELETE FROM violations").rowcount
        a_deleted = conn.execute("DELETE FROM officer_alerts").rowcount

        # Reset auto-increment ID counters back to 1
        conn.execute("DELETE FROM sqlite_sequence WHERE name IN ('violations', 'officer_alerts')")
        conn.commit()
        conn.execute("VACUUM")

        print("=" * 55)
        print("  PARK-ALERT DASHBOARDS RESET COMPLETED")
        print("=" * 55)
        print(f"  - Deleted {v_deleted} violation records (Unpaid/Paid feed)")
        print(f"  - Deleted {a_deleted} alert records (Unreadable dashboard)")
        print("  - Preserved all registered vehicles and officer logins")
        print("  - Auto-increment IDs reset back to #1")
        print("=" * 55)
        print("  Dashboards are now clean at 0 violations!")
        print("=" * 55)

if __name__ == "__main__":
    reset_violations()
