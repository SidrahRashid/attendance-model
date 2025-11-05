# scripts/consolidate_attendance.py
import pandas as pd
import os

IN = 'attendance_log.csv'
OUT_CSV = 'final_attendance.csv'
OUT_XLSX = 'final_attendance.xlsx'

if not os.path.exists(IN):
    raise SystemExit(f"Input file not found: {IN}")

df = pd.read_csv(IN, dtype=str).fillna('')
# Ensure consistent columns
expected = ['name','status','first_seen','emotion']
for c in expected:
    if c not in df.columns:
        df[c] = ''

# Normalize values
df['status'] = df['status'].str.lower().str.strip()
df['first_seen'] = df['first_seen'].str.strip()
df['emotion'] = df['emotion'].str.strip()

final_rows = []
for name, group in df.groupby('name'):
    group = group.copy()
    # If any present rows exist -> mark present
    present_rows = group[group['status']=='present']
    if not present_rows.empty:
        # choose earliest first_seen that is non-empty
        valid = present_rows[present_rows['first_seen']!='']
        if not valid.empty:
            idx = valid['first_seen'].sort_values().index[0]
            first_seen = group.loc[idx, 'first_seen']
            emotion = group.loc[idx, 'emotion']
        else:
            # fallback to first present row
            first_seen = present_rows.iloc[0]['first_seen']
            emotion = present_rows.iloc[0]['emotion']
        final_rows.append({'name': name, 'status': 'present', 'first_seen': first_seen, 'emotion': emotion})
    else:
        # no present rows => absent
        final_rows.append({'name': name, 'status': 'absent', 'first_seen': '', 'emotion': ''})

final_df = pd.DataFrame(final_rows).sort_values('name')
final_df.to_csv(OUT_CSV, index=False)
# Save Excel too if openpyxl available
try:
    final_df.to_excel(OUT_XLSX, index=False)
    print(f"Wrote {OUT_CSV} and {OUT_XLSX}")
except Exception:
    print(f"Wrote {OUT_CSV} (Excel not written — install openpyxl if needed)")
