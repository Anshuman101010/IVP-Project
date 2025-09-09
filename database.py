import sqlite3

DB_FILE = 'plates.db'

def create_database():
    """Creates the SQLite database and the 'logs' table if they don't exist."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Updated table structure to include entry/exit type
        create_table_query = """
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            plate_number TEXT NOT NULL,
            entry_type TEXT NOT NULL
        );
        """
        
        cursor.execute(create_table_query)
        conn.commit()
        print(f"Database '{DB_FILE}' and table 'logs' checked/created successfully.")

    except sqlite3.Error as e:
        print(f"An error occurred: {e}")
    finally:
        if conn:
            conn.close()

if __name__ == "__main__":
    create_database()

