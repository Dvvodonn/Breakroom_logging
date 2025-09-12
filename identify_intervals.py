# Import required libraries
import pandas as pd
from io import StringIO
from azure.identity import DefaultAzureCredential
from azure.storage.blob import ContainerClient
import re
from datetime import datetime, timezone, timedelta
import pytz
import matplotlib.pyplot as plt
import argparse


import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

# Azure blob storage setup
account_url = "https://altacompvision.blob.core.windows.net/"
container_name = "peoplecount"

credential = DefaultAzureCredential()
container_client = ContainerClient(account_url=account_url, container_name=container_name, credential=credential)


def get_sorted_blob_names(container_client, location=None):
    """
    Get sorted list of blob names by timestamp, filtered by location and sort_line pattern.
    
    Args:
        container_client: Azure container client
        location (str, optional): Location to filter by (e.g., 'renton', 'hudson')
    
    Returns:
        list: Sorted list of blob names matching {location}/sort_line_ pattern
    """
    def extract_timestamp(blob_name):
        match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
        if match:
            return datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
        return None

    blob_list = container_client.list_blobs()
    
    # Collect blobs and timestamps
    blobs_with_timestamps = []
    for blob in blob_list:
        # Filter by location and sort_line pattern if location specified
        if location and not blob.name.startswith(f"{location}/sort_line_"):
            continue
            
        ts = extract_timestamp(blob.name)
        if ts is not None:
            blobs_with_timestamps.append((ts, blob.name))

    # Sort by timestamp
    blobs_sorted = sorted(blobs_with_timestamps, key=lambda x: x[0])
    sorted_blob_names = [name for _, name in blobs_sorted]
    
    return sorted_blob_names


def extract_unique_pacific_dates(blob_names):
    """
    Extract UTC timestamps from blob names, convert to Pacific time, 
    and return unique Pacific dates.
    
    Args:
        blob_names (list): List of blob names with embedded UTC timestamps
        
    Returns:
        list: Sorted list of unique Pacific dates (YYYY-MM-DD format)
    """

    
    def extract_utc_timestamp(blob_name):
        """Extract UTC timestamp from blob name and convert to Pacific time"""
        match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
        if match:
            # Parse as UTC timestamp
            utc_dt = datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
            utc_dt = utc_dt.replace(tzinfo=timezone.utc)
            
            # Convert to Pacific time (handles DST automatically)
            pacific_tz = pytz.timezone('America/Los_Angeles')
            pacific_dt = utc_dt.astimezone(pacific_tz)
            
            return pacific_dt
        return None
    
    pacific_dates = set()
    
    for blob_name in blob_names:
        pacific_timestamp = extract_utc_timestamp(blob_name)
        if pacific_timestamp:
            # Extract date part (YYYY-MM-DD) and add to set
            pacific_date = pacific_timestamp.strftime('%Y-%m-%d')
            pacific_dates.add(pacific_date)
    
    # Return sorted list of unique dates
    return sorted(list(pacific_dates))

def load_blob_csv(blob_name, container_client):
    """
    Load CSV data from a blob and return as pandas DataFrame.
    
    Args:
        blob_name (str): Name of the blob to download
        container_client: Azure ContainerClient object
        
    Returns:
        pd.DataFrame: DataFrame with columns ['time_s', 'people_count', 'timestamp']
    """
    try:
        
        # Extract timestamp from blob name
        def extract_blob_timestamp(blob_name):
            match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
            if match:
                # Parse as UTC first, then convert to Pacific time
                utc_dt = datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
                utc_dt = utc_dt.replace(tzinfo=timezone.utc)
                
                # Convert to Pacific time (handles DST automatically)
                pacific_tz = pytz.timezone('America/Los_Angeles')
                pacific_dt = utc_dt.astimezone(pacific_tz)
                
                return pacific_dt
            return None
        
        def time_string_to_seconds(time_str):
            """Convert time string like '00:00:21' to seconds (float)"""
            try:
                # Handle string format
                if isinstance(time_str, str):
                    # Check if it's in HH:MM:SS format
                    if ':' in time_str:
                        parts = time_str.split(':')
                        if len(parts) == 3:
                            hours, minutes, seconds = parts
                            total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
                            return total_seconds
                        elif len(parts) == 2:
                            minutes, seconds = parts
                            total_seconds = int(minutes) * 60 + float(seconds)
                            return total_seconds
                    else:
                        # Try to convert directly to float
                        return float(time_str)
                else:
                    # Already numeric
                    return float(time_str)
            except (ValueError, TypeError):
                return None
        
        blob_timestamp = extract_blob_timestamp(blob_name)
        if blob_timestamp is None:
            print(f"Warning: Could not extract timestamp from blob name: {blob_name}")
        
        # Download blob content
        blob_client = container_client.get_blob_client(blob_name)
        blob_data = blob_client.download_blob().readall()
        
        # Convert bytes to string
        csv_string = blob_data.decode('utf-8')
        
        # Create DataFrame from CSV string
        df = pd.read_csv(StringIO(csv_string))
        
        # Ensure proper column names
        if len(df.columns) == 2:
            df.columns = ['time_s', 'people_count']
        else:
            print(f"Warning: Expected 2 columns, got {len(df.columns)} in {blob_name}")
        
        # Add timestamp column if we have a valid blob timestamp
        if blob_timestamp is not None and 'time_s' in df.columns:
            # Convert time_s to seconds (handles both string time format and numeric)
            df['time_s_numeric'] = df['time_s'].apply(time_string_to_seconds)
            
            # Check for any conversion errors
            if df['time_s_numeric'].isna().any():
                print(f"Warning: Some time_s values could not be converted in {blob_name}")
                print(f"Problematic values: {df[df['time_s_numeric'].isna()]['time_s'].unique()}")
            
            # Convert numeric seconds to timedelta and add to blob timestamp (Pacific time)
            df['timestamp'] = blob_timestamp + pd.to_timedelta(df['time_s_numeric'], unit='s')
            
            # Drop the temporary numeric column
            df = df.drop('time_s_numeric', axis=1)
        else:
            # Add empty timestamp column if we can't calculate it
            df['timestamp'] = pd.NaT
            print(f"Warning: Could not calculate timestamps for {blob_name}")
        
        return df
        
    except Exception as e:
        print(f"Error loading blob {blob_name}: {e}")
        return pd.DataFrame(columns=['time_s', 'people_count', 'timestamp'])




# Parse command line arguments
parser = argparse.ArgumentParser(description='Analyze breakroom activity intervals')
parser.add_argument('--location', required=True, help='Location to analyze (e.g., recovery1)')
parser.add_argument('--target-date', required=True, help='Target date to analyze (format: YYYY-MM-DD)')
args = parser.parse_args()

# Get sorted blob names and extract unique Pacific dates
sorted_blob_names = get_sorted_blob_names(container_client, location=args.location)

# Extract unique Pacific dates
unique_pacific_dates = extract_unique_pacific_dates(sorted_blob_names)

# Exit if no unique Pacific dates found
if not unique_pacific_dates:
    print("No unique Pacific dates found. Exiting.")
    exit()

# Use the target date provided as argument
target_date = args.target_date
print(f"Analyzing target date: {target_date}")

# Validate that the provided date exists in our data
if target_date not in unique_pacific_dates:
    print(f"Error: Date {target_date} not found in available dates.")
    print(f"Available dates: {unique_pacific_dates}")
    exit()
target_date_alias = target_date  # Alias for target_date
current_sequence_start = target_date  # This is the date we want to focus on
target_date_obj = datetime.strptime(current_sequence_start, '%Y-%m-%d').date()

print(f"Using target date: {current_sequence_start}")

# Check if processing has already been completed for this location-date combination
print(f"\nChecking if processing already completed for {args.location} on {target_date}...")
try:
    from azure.storage.blob import ContainerClient
    
    # Create container client for casereports
    account_url = "https://altacompvision.blob.core.windows.net/"
    reports_container_client = ContainerClient(account_url=account_url, container_name="casereports", credential=credential)
    
    # Check for completion manifest file
    date_folder = f"date_{target_date_obj.strftime('%Y%m%d')}"
    completion_manifest_blob_path = f"{args.location}/{date_folder}/PROCESSING_COMPLETE.txt"
    
    # Try to access the completion file
    completion_blob_client = reports_container_client.get_blob_client(completion_manifest_blob_path)
    
    if completion_blob_client.exists():
        print(f"✅ Processing already completed for {args.location} on {target_date}")
        print(f"📋 Completion manifest found: {completion_manifest_blob_path}")
        print(f"🚫 Skipping processing to avoid duplication")
        print(f"💡 To reprocess, delete the completion file: {completion_manifest_blob_path}")
        exit(0)
    else:
        print(f"🔄 No completion manifest found - proceeding with processing")
        
except Exception as e:
    print(f"⚠️ Error checking completion status: {e}")
    print(f"🔄 Proceeding with processing...")

# Check if there's a blob at least 4 hours after target_date end time
# target_date is in Pacific time, blob names are in UTC

# Convert target_date (Pacific date) to end of day Pacific time
pacific_tz = pytz.timezone('US/Pacific')
utc_tz = pytz.timezone('UTC')

# Parse target_date date and set to end of day (23:59:59) in Pacific
target_date_date = datetime.strptime(target_date, '%Y-%m-%d')
target_date_end_pacific = pacific_tz.localize(
    target_date_date.replace(hour=23, minute=59, second=59)
)

# Convert to UTC and add 4 hours
target_utc_time = target_date_end_pacific.astimezone(utc_tz) + timedelta(hours=4)

print(f"Target date: {target_date}")
print(f"Looking for blob with timestamp >= {target_utc_time.strftime('%Y-%m-%d %H:%M:%S')} UTC")

# Check if any blob meets the criteria
found_qualifying_blob = False
qualifying_blob_timestamp = None
qualifying_blob_name = None

for blob_name in sorted_blob_names:
    # Extract timestamp from blob name
    match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
    if match:
        blob_timestamp_str = match.group(1)
        blob_timestamp = datetime.strptime(blob_timestamp_str, "%Y-%m-%d_%H-%M-%S")
        blob_timestamp_utc = utc_tz.localize(blob_timestamp)
        
        if blob_timestamp_utc >= target_utc_time:
            print(f"Found qualifying blob: {blob_name} (timestamp: {blob_timestamp_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC)")
            found_qualifying_blob = True
            qualifying_blob_timestamp = blob_timestamp_utc
            qualifying_blob_name = blob_name
            break

if not found_qualifying_blob:
    print("No qualifying blob found with required timestamp.")
    exit()

# Filter sorted_blob_names to only include blobs within the time range
# From target_date (20:00 of previous day Pacific) to qualifying_blob_timestamp (UTC)
target_date_parsed = datetime.strptime(target_date, '%Y-%m-%d')
previous_day = target_date_parsed - timedelta(days=1)
target_date_begin_pacific = pacific_tz.localize(
    previous_day.replace(hour=20, minute=0, second=0)
)
start_time_utc = target_date_begin_pacific.astimezone(utc_tz)

print(f"Filtering blobs from {start_time_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC to {qualifying_blob_timestamp.strftime('%Y-%m-%d %H:%M:%S')} UTC")

filtered_blob_names = []
for blob_name in sorted_blob_names:
    # Extract timestamp from blob name
    match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
    if match:
        blob_timestamp_str = match.group(1)
        blob_timestamp = datetime.strptime(blob_timestamp_str, "%Y-%m-%d_%H-%M-%S")
        blob_timestamp_utc = utc_tz.localize(blob_timestamp)
        
        # Include blobs within the time range
        if start_time_utc <= blob_timestamp_utc <= qualifying_blob_timestamp:
            filtered_blob_names.append(blob_name)

# Update sorted_blob_names with filtered list
sorted_blob_names = filtered_blob_names
print(f"Filtered to {len(sorted_blob_names)} blobs within time range")

# Now collect timestamps from the filtered blobs for the specified location and sort_line category
print(f"\nCollecting timestamps from {args.location}/sort_line blobs...")

def load_blob_csv(blob_name, container_client):
    """
    Load CSV data from a blob and return as pandas DataFrame.
    
    Args:
        blob_name (str): Name of the blob to download
        container_client: Azure ContainerClient object
        
    Returns:
        pd.DataFrame: DataFrame with columns ['time_s', 'people_count', 'timestamp']
    """
    try:

        
        # Extract timestamp from blob name
        def extract_blob_timestamp(blob_name):
            match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
            if match:
                # Parse as UTC first, then convert to Pacific time
                utc_dt = datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S")
                utc_dt = utc_dt.replace(tzinfo=timezone.utc)
                
                # Convert to Pacific time (handles DST automatically)
                pacific_tz = pytz.timezone('America/Los_Angeles')
                pacific_dt = utc_dt.astimezone(pacific_tz)
                
                return pacific_dt
            return None
        
        def time_string_to_seconds(time_str):
            """Convert time string like '00:00:21' to seconds (float)"""
            try:
                # Handle string format
                if isinstance(time_str, str):
                    # Check if it's in HH:MM:SS format
                    if ':' in time_str:
                        parts = time_str.split(':')
                        if len(parts) == 3:
                            hours, minutes, seconds = parts
                            total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
                            return total_seconds
                        elif len(parts) == 2:
                            minutes, seconds = parts
                            total_seconds = int(minutes) * 60 + float(seconds)
                            return total_seconds
                    else:
                        # Try to convert directly to float
                        return float(time_str)
                else:
                    # Already numeric
                    return float(time_str)
            except (ValueError, TypeError):
                return None
        
        blob_timestamp = extract_blob_timestamp(blob_name)
        if blob_timestamp is None:
            print(f"Warning: Could not extract timestamp from blob name: {blob_name}")
        
        # Download blob content
        blob_client = container_client.get_blob_client(blob_name)
        blob_data = blob_client.download_blob().readall()
        
        # Convert bytes to string
        csv_string = blob_data.decode('utf-8')
        
        # Create DataFrame from CSV string
        df = pd.read_csv(StringIO(csv_string))
        
        # Ensure proper column names
        if len(df.columns) == 2:
            df.columns = ['time_s', 'people_count']
        else:
            print(f"Warning: Expected 2 columns, got {len(df.columns)} in {blob_name}")
        
        # Add timestamp column if we have a valid blob timestamp
        if blob_timestamp is not None and 'time_s' in df.columns:
            # Convert time_s to seconds (handles both string time format and numeric)
            df['time_s_numeric'] = df['time_s'].apply(time_string_to_seconds)
            
            # Check for any conversion errors
            if df['time_s_numeric'].isna().any():
                print(f"Warning: Some time_s values could not be converted in {blob_name}")
                print(f"Problematic values: {df[df['time_s_numeric'].isna()]['time_s'].unique()}")
            
            # Convert numeric seconds to timedelta and add to blob timestamp (Pacific time)
            df['timestamp'] = blob_timestamp + pd.to_timedelta(df['time_s_numeric'], unit='s')
            
            # Drop the temporary numeric column
            df = df.drop('time_s_numeric', axis=1)
        else:
            # Add empty timestamp column if we can't calculate it
            df['timestamp'] = pd.NaT
            print(f"Warning: Could not calculate timestamps for {blob_name}")
        
        return df
        
    except Exception as e:
        print(f"Error loading blob {blob_name}: {e}")
        return pd.DataFrame(columns=['time_s', 'people_count', 'timestamp'])

# Collect timestamps from sort_line blobs for the specified location
time_stamps = []

for sorted_blob_name in sorted_blob_names:
    location_from_blob = sorted_blob_name.split('/')[0]
    camera = sorted_blob_name.split('/')[1]
    
    # Only process sort_line cameras for the specified location
    if camera.startswith("sort_line_") and location_from_blob == args.location:
        #print(f"Processing {camera} for {location_from_blob}...")
        
        # Load the data
        data_set = load_blob_csv(sorted_blob_name, container_client)
        unique_time_stamps = data_set['timestamp'].unique()
        
        # Add unique timestamps to the list (extend to combine multiple files)
        time_stamps.extend(unique_time_stamps)

# Remove duplicates and sort timestamps
# Remove NaT values and duplicates, then sort
valid_timestamps = [ts for ts in time_stamps if pd.notna(ts)]
time_stamps_sorted = sorted(list(set(valid_timestamps)))

print(f"\nCollected {len(time_stamps_sorted)} unique timestamps from {args.location}/sort_line blobs")
if len(time_stamps_sorted) > 0:
    first_ts = time_stamps_sorted[0]
    last_ts = time_stamps_sorted[-1]
    print(f"Time range: {first_ts} to {last_ts}")
else:
    print("No valid timestamps found. Exiting.")
    exit()

# Build pivot table with timestamps and camera data
print(f"\nBuilding pivot table for {args.location}/sort_line cameras...")

# Create pivot table with timestamps as the master timeline
pivot_table = pd.DataFrame({'timestamp': time_stamps_sorted})

# Process each sort_line blob to add camera columns
for sorted_blob_name in sorted_blob_names:    
    location_from_blob = sorted_blob_name.split('/')[0]
    camera = sorted_blob_name.split('/')[1]

    # Only process sort_line cameras for the specified location
    if camera.startswith("sort_line_") and location_from_blob == args.location:
        #print(f"Processing {camera} for {location_from_blob}...")
        data_set = load_blob_csv(sorted_blob_name, container_client)
        
        # Add new column if it doesn't exist
        if camera not in pivot_table.columns:
            pivot_table[camera] = None
        
        # Get the valid time range from data_set
        data_set_clean = data_set.dropna(subset=['timestamp'])
        if len(data_set_clean) == 0:
            print(f"  Warning: No valid timestamps in {camera}")
            continue
            
        min_timestamp = data_set_clean['timestamp'].min()
        max_timestamp = data_set_clean['timestamp'].max()
        
        print(f"  Data range: {min_timestamp} to {max_timestamp}")
        
        # Fill values with matching or interpolated data
        for idx, row in pivot_table.iterrows():
            master_timestamp = row['timestamp']
            
            # Check if timestamp is outside data range
            if master_timestamp < min_timestamp or master_timestamp > max_timestamp:
                continue
            
            # Look for exact match first
            exact_match = data_set_clean[data_set_clean['timestamp'] == master_timestamp]
            if len(exact_match) > 0:
                pivot_table.at[idx, camera] = exact_match['people_count'].iloc[0]
                continue
            
            # If no exact match, interpolate between closest timestamps
            lower_data = data_set_clean[data_set_clean['timestamp'] < master_timestamp]
            higher_data = data_set_clean[data_set_clean['timestamp'] > master_timestamp]
            
            if len(lower_data) > 0 and len(higher_data) > 0:
                # Get closest lower and higher timestamps
                lower_row = lower_data.loc[lower_data['timestamp'].idxmax()]
                higher_row = higher_data.loc[higher_data['timestamp'].idxmin()]
                
                # Calculate average of the two closest values
                interpolated_value = (lower_row['people_count'] + higher_row['people_count']) / 2
                pivot_table.at[idx, camera] = interpolated_value
            elif len(lower_data) > 0:
                # Only lower data available, use the closest lower value
                lower_row = lower_data.loc[lower_data['timestamp'].idxmax()]
                pivot_table.at[idx, camera] = lower_row['people_count']
            elif len(higher_data) > 0:
                # Only higher data available, use the closest higher value
                higher_row = higher_data.loc[higher_data['timestamp'].idxmin()]
                pivot_table.at[idx, camera] = higher_row['people_count']
            else:
                # No data available (shouldn't happen within range)
                pivot_table.at[idx, camera] = None
        
        print(f"  Added {camera} column with {pivot_table[camera].notna().sum()} valid values")

# Sort by timestamp and set as index
pivot_table.sort_values('timestamp', inplace=True)
pivot_table.index = pivot_table['timestamp']
pivot_table.drop('timestamp', axis=1, inplace=True)

print(f"\nPivot table created with shape: {pivot_table.shape}")
print(f"Columns: {list(pivot_table.columns)}")
print(f"Data completeness: {len(pivot_table.dropna())/len(pivot_table)*100:.1f}%")

# Add Total Sum column
sort_line_columns = [col for col in pivot_table.columns if col.startswith('sort_line_')]
pivot_table['Total Sum'] = pivot_table[sort_line_columns].replace({None: pd.NA}).sum(axis=1, skipna=False)


print(f"\nPivot table ready for analysis!")
print(f"Time range: {pivot_table.index.min()} to {pivot_table.index.max()}")
print(f"Duration: {(pivot_table.index.max() - pivot_table.index.min()).total_seconds() / 3600:.1f} hours")

# Add people_count column as sum of all sorting line columns
sort_line_columns = [col for col in pivot_table.columns if col.startswith('sort_line_')]
pivot_table['Total Sum'] = pivot_table[sort_line_columns].replace({None: pd.NA}).sum(axis=1, skipna=False)

# Convert Total Sum to numeric, replacing pd.NA with NaN for rolling operations
pivot_table['Total Sum Numeric'] = pd.to_numeric(pivot_table['Total Sum'], errors='coerce')

print(f"\nAdding smoothed columns to pivot table...")

# Add 5-minute median smoothed values as a column
smoothed_values = pivot_table['Total Sum Numeric'].resample('5T').median()
# Reindex to match original pivot_table timestamps, forward fill for missing values
pivot_table['Total Sum Smoothed'] = smoothed_values.reindex(pivot_table.index, method='ffill')

# Add 10-minute median smoothed values as a column
pivot_table['Total Sum Smoothed 10min'] = (
    pivot_table['Total Sum Numeric']
    .rolling('10T', min_periods=1)
    .median()
)

# Replace Total Sum with numeric version and clean up
pivot_table['Total Sum'] = pivot_table['Total Sum Numeric']
pivot_table.drop('Total Sum Numeric', axis=1, inplace=True)

# Add LOWESS smoothed column (20-minute window)
print("Adding LOWESS smoothed column...")

# Import required libraries for LOWESS
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

# LOWESS configuration
target_col = 'Total Sum'
out_col = 'Total Sum Smoothed 20min'
window_min = 20  # desired smoothing window in minutes

# Work on a clean 1D series with a DatetimeIndex
s = pivot_table[target_col].astype(float).dropna()
if not isinstance(s.index, pd.DatetimeIndex):
    raise TypeError("Series index must be a DatetimeIndex for time-based LOWESS.")

# Convert time to seconds for LOWESS x-values
t = s.index.view('int64') / 1e9  # epoch seconds as float

# Choose LOWESS 'frac' so it roughly spans the desired window
if len(s) >= 3:
    # median sampling step in seconds (fallback to 60s if irregular/empty diff)
    dt_sec = np.median(np.diff(s.index.values).astype('timedelta64[s]').astype(float))
    if not np.isfinite(dt_sec) or dt_sec <= 0:
        dt_sec = 60.0
else:
    dt_sec = 60.0

window_sec = window_min * 60.0
pts_in_window = max(5, int(round(window_sec / max(dt_sec, 1.0))))  # at least a few points
frac = min(0.99, max(5 / len(s), pts_in_window / len(s)))          # keep in (0,1)

# Run LOWESS (it=1 for robust fit; increase to 2 for more outlier resistance)
y_smooth = lowess(
    endog=s.values,
    exog=t,
    frac=frac,
    it=1,
    is_sorted=True,
    return_sorted=False
)

# Reindex back to the full pivot_table timeline (interpolate across gaps)
smoothed = pd.Series(y_smooth, index=s.index).reindex(pivot_table.index)
smoothed = smoothed.interpolate(method='time').ffill().bfill()

pivot_table[out_col] = smoothed

print(f"✅ Pivot table processing complete!")
print(f"Final columns: {list(pivot_table.columns)}")
print(f"Final shape: {pivot_table.shape}")

# Display sample of final pivot table
print(f"\nFinal pivot table sample:")
print(pivot_table.sample(5))

print(f"\nPivot table is ready for peak-to-bottom analysis!")
print(f"Key columns available:")
print(f"  - 'Total Sum': Raw aggregated people count")
print(f"  - 'Total Sum Smoothed': 5-minute median smoothed")
print(f"  - 'Total Sum Smoothed 10min': 10-minute rolling median")
print(f"  - 'Total Sum Smoothed 20min': 20-minute LOWESS smoothed (recommended for analysis)")


def find_local_extrema_real_data(arr, peak_threshold=2.0, bottom_threshold=0.5):
    """
    Identifies local maxima and minima indices in the array.
    Handles zero-clipped bottoms by detecting transition points.
    Only captures peaks above peak_threshold and bottoms below bottom_threshold.
    
    Args:
        arr: pandas Series with values to analyze
        peak_threshold: minimum value for a point to be considered a peak (default: 2.0)
        bottom_threshold: maximum value for a point to be considered a bottom (default: 0.5)
    
    Returns:
        peaks: list of indices where local maxima occur (above threshold)
        bottoms: list of indices where local minima occur (below threshold)
    """
    peaks = []
    bottoms = []
    values = arr.values
    n = len(values)
    
    for i in range(1, n-1):
        # Check for local maximum (strict) and above threshold
        if values[i] > values[i-1] and values[i] > values[i+1] and values[i] > peak_threshold:
            peaks.append(i)
        # Check for local minimum (strict) and below threshold
        elif values[i] < values[i-1] and values[i] < values[i+1] and values[i] < bottom_threshold:
            bottoms.append(i)
    
    # Handle zero-clipped bottoms: find points where signal first hits zero after decreasing
    # Only if they meet the bottom threshold (which they will since 0 < 0.5)
    for i in range(1, n-1):
        if values[i] == 0 and values[i-1] > 0 and values[i] < bottom_threshold:
            # This is where the signal first hits zero - mark it as a bottom
            bottoms.append(i)
    
    # Sort bottoms to maintain order and remove duplicates
    bottoms = sorted(list(set(bottoms)))
    
    return peaks, bottoms

def find_peak_to_bottom_areas_real_data(arr):
    """
    Finds intervals where the data goes from a local peak to the next local bottom.
    
    Args:
        arr: pandas Series with values to analyze
    
    Returns:
        List of tuples: (peak_index, bottom_index) for peak-to-bottom intervals
    """
    peaks, bottoms = find_local_extrema_real_data(arr)
    result = []
    all_extrema = sorted(peaks + bottoms)
    
    for idx, i in enumerate(all_extrema[:-1]):
        if i in peaks and all_extrema[idx+1] in bottoms:
            result.append((i, all_extrema[idx+1]))
    
    return result

# Test the functions on the real data

target_column = 'Total Sum Smoothed 20min'
peak_to_bottom_areas = find_peak_to_bottom_areas_real_data(pivot_table[target_column])

print(f"Found {len(peak_to_bottom_areas)} peak-to-bottom areas in real data (before filtering):")

# Filter out intervals shorter than 5 minutes and ensure consecutive dates
filtered_areas = []

# Get all unique dates from peak start times (Pacific timezone)
peak_dates = set()
for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
    peak_time = pivot_table.index[peak_idx]
    peak_date = peak_time.date()  # Pacific timezone date
    peak_dates.add(peak_date)

# Sort dates and find consecutive date ranges
sorted_dates = sorted(peak_dates)
consecutive_dates = set()

if len(sorted_dates) > 1:
    # Find consecutive date sequences
    for i in range(len(sorted_dates) - 1):
        current_date = sorted_dates[i]
        next_date = sorted_dates[i + 1]
        
        # Check if dates are consecutive (1 day apart)
        if (next_date - current_date).days == 1:
            consecutive_dates.add(current_date)
            consecutive_dates.add(next_date)

print(f"Consecutive dates found: {sorted(consecutive_dates)}")

for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
    peak_time = pivot_table.index[peak_idx]
    bottom_time = pivot_table.index[bottom_idx]
    duration_minutes = (bottom_time - peak_time).total_seconds() / 60
    peak_date = peak_time.date()  # Pacific timezone date
    
    # Apply both duration and current_sequence_start date filters
    if duration_minutes >= 5.0 and peak_date == target_date_obj:
        filtered_areas.append((peak_idx, bottom_idx))
        print(f"  Kept Area {i+1}: {duration_minutes:.1f} minutes (date: {peak_date})")
    else:
        reason = []
        if duration_minutes < 5.0:
            reason.append("too short")
        if peak_date != target_date_obj:
            reason.append(f"not on target date ({target_date_obj})")
        print(f"  Filtered out Area {i+1}: {duration_minutes:.1f} minutes (date: {peak_date}) - {', '.join(reason)}")

# Replace the original list with the filtered one
peak_to_bottom_areas = filtered_areas

print(f"\nAfter filtering: {len(peak_to_bottom_areas)} peak-to-bottom areas remain:")
for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
    peak_time = pivot_table.index[peak_idx]
    bottom_time = pivot_table.index[bottom_idx]
    peak_value = pivot_table[target_column].iloc[peak_idx]
    bottom_value = pivot_table[target_column].iloc[bottom_idx]
    duration_minutes = (bottom_time - peak_time).total_seconds() / 60
    
    # Convert to UTC
    peak_time_utc = peak_time.astimezone(pytz.UTC)
    bottom_time_utc = bottom_time.astimezone(pytz.UTC)
    
    print(f"Area {i+1}: Peak at {peak_time} (UTC: {peak_time_utc}) (value: {peak_value:.2f}) to Bottom at {bottom_time} (UTC: {bottom_time_utc}) (value: {bottom_value:.2f}) - Duration: {duration_minutes:.1f} minutes")


def generate_interval_plots(pivot_table, peak_to_bottom_areas, location, target_date_obj):
    """
    Generate 6-hour interval plots with peak-to-bottom detection and save to PDF in casereports container.
    Only shows data from target date.
    
    Args:
        pivot_table: DataFrame with timestamp index and people count data
        peak_to_bottom_areas: List of (peak_idx, bottom_idx) tuples (already filtered for target date)
        location: Location name for the filename
        target_date_obj: Date object for the target date
    """
    import matplotlib.dates as mdates
    import os
    from azure.storage.blob import ContainerClient
    import io
    
    # Filter pivot_table to only include target date
    pivot_table_filtered = pivot_table[pivot_table.index.date == target_date_obj]
    
    if len(pivot_table_filtered) == 0:
        print(f"No data found for target date: {target_date_obj}")
        return None
    
    print(f"Plotting data only for target date: {target_date_obj}")
    
    # Get the time range for the filtered data
    start_time = pivot_table_filtered.index.min()
    end_time = pivot_table_filtered.index.max()

    # Calculate absolute 6-hour intervals only for current_sequence_start date
    from datetime import datetime, timedelta

    # Create absolute 6-hour intervals for the single date
    time_intervals = []
    
    # Create 4 intervals for the target date: 00-06, 06-12, 12-18, 18-24
    for hour_start in [0, 6, 12, 18]:
        interval_start = datetime.combine(target_date_obj, datetime.min.time()).replace(hour=hour_start)
        interval_end = interval_start + timedelta(hours=6)
        
        # Convert to timezone-aware timestamps matching pivot_table index
        if hasattr(start_time, 'tzinfo') and start_time.tzinfo is not None:
            # If pivot_table has timezone info, apply the same timezone
            import pytz
            tz = start_time.tzinfo
            interval_start = tz.localize(interval_start.replace(tzinfo=None))
            interval_end = tz.localize(interval_end.replace(tzinfo=None))
        
        # Only include intervals that overlap with our filtered data
        if interval_end > start_time and interval_start < end_time:
            time_intervals.append((interval_start, interval_end))

    # Create subplots - one for each 6-hour interval
    fig, axes = plt.subplots(len(time_intervals), 1, figsize=(16, 6*len(time_intervals)), sharex=False)

    # If only one interval, make axes a list for consistency
    if len(time_intervals) == 1:
        axes = [axes]

    # Get peak-to-bottom data for the filtered data
    target_column = 'Total Sum Smoothed 20min'
    peaks, bottoms = find_local_extrema_real_data(pivot_table_filtered[target_column])
    
    # Adjust peak/bottom indices to match filtered data
    filtered_peak_indices = []
    filtered_bottom_indices = []
    
    # Map original indices to filtered indices for peak_to_bottom_areas
    original_to_filtered_mapping = {}
    for filtered_idx, original_timestamp in enumerate(pivot_table_filtered.index):
        original_idx = pivot_table.index.get_loc(original_timestamp)
        original_to_filtered_mapping[original_idx] = filtered_idx
    
    # Convert peak_to_bottom_areas indices to filtered data indices
    filtered_peak_to_bottom_areas = []
    for peak_idx, bottom_idx in peak_to_bottom_areas:
        if peak_idx in original_to_filtered_mapping and bottom_idx in original_to_filtered_mapping:
            filtered_peak_idx = original_to_filtered_mapping[peak_idx]
            filtered_bottom_idx = original_to_filtered_mapping[bottom_idx]
            filtered_peak_to_bottom_areas.append((filtered_peak_idx, filtered_bottom_idx))
    
    colors = ['orange', 'yellow', 'cyan', 'magenta', 'lightgreen', 'pink']

    for i, (interval_start, interval_end) in enumerate(time_intervals):
        # Filter data for this time interval (using filtered pivot table)
        mask = (pivot_table_filtered.index >= interval_start) & (pivot_table_filtered.index <= interval_end)
        interval_data = pivot_table_filtered[mask]
        
        if len(interval_data) > 0:
            # Plot the three smoothing lines
            axes[i].plot(interval_data.index, interval_data['Total Sum'], 
                        linewidth=1, alpha=0.4, color='lightblue', label='Original Data')
            axes[i].plot(interval_data.index, interval_data['Total Sum Smoothed'], 
                        linewidth=2, alpha=0.8, color='darkblue', label='5-Min Median Smoothed')
            axes[i].plot(interval_data.index, interval_data['Total Sum Smoothed 20min'], 
                        linewidth=3, alpha=0.9, color='red', label='Smoothed 20min (LOWESS)')
            
            # Filter peaks and bottoms for this interval (using filtered data indices)
            interval_peaks = [idx for idx in peaks if interval_start <= pivot_table_filtered.index[idx] <= interval_end]
            interval_bottoms = [idx for idx in bottoms if interval_start <= pivot_table_filtered.index[idx] <= interval_end]
            
            # Plot peaks as red circles for this interval
            if interval_peaks:
                peak_times = pivot_table_filtered.index[interval_peaks]
                peak_values = pivot_table_filtered[target_column].iloc[interval_peaks]
                axes[i].plot(peak_times, peak_values, 'ro', markersize=8, label='Detected Peaks', zorder=5)
            
            # Plot bottoms as green circles for this interval
            if interval_bottoms:
                bottom_times = pivot_table_filtered.index[interval_bottoms]
                bottom_values = pivot_table_filtered[target_column].iloc[interval_bottoms]
                axes[i].plot(bottom_times, bottom_values, 'go', markersize=8, label='Detected Bottoms', zorder=5)
            
            # Highlight ONLY the filtered peak-to-bottom areas that fall within this interval
            for j, (filtered_peak_idx, filtered_bottom_idx) in enumerate(filtered_peak_to_bottom_areas):
                peak_time = pivot_table_filtered.index[filtered_peak_idx]
                bottom_time = pivot_table_filtered.index[filtered_bottom_idx]
                
                # Check if this peak-to-bottom area overlaps with current interval
                if (peak_time >= interval_start and peak_time <= interval_end) or \
                   (bottom_time >= interval_start and bottom_time <= interval_end) or \
                   (peak_time <= interval_start and bottom_time >= interval_end):
                    
                    color = colors[j % len(colors)]
                    
                    # Get the overlapping portion of data for this interval (using filtered data)
                    area_start = max(interval_start, peak_time)
                    area_end = min(interval_end, bottom_time)
                    area_mask = (interval_data.index >= area_start) & (interval_data.index <= area_end)
                    area_data = interval_data[area_mask]
                    
                    if len(area_data) > 0:
                        # Fill the area under the curve for this interval portion
                        axes[i].fill_between(area_data.index, 
                                           area_data[target_column], 
                                           alpha=0.3, color=color, 
                                           label=f'Peak-to-Bottom Area {j+1}', zorder=1)
            
            # Formatting for this subplot
            axes[i].set_ylabel('People Count', fontsize=10)
            axes[i].set_title(f'6-Hour Interval {i+1}: {interval_start.strftime("%Y-%m-%d %H:%M")} to {interval_end.strftime("%Y-%m-%d %H:%M")}', 
                             fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc='upper left')
            
            # Format x-axis to show absolute timestamps (date and time) in Pacific timezone
            import pytz
            pacific_tz = pytz.timezone('America/Los_Angeles')
            axes[i].xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M', tz=pacific_tz))
            axes[i].xaxis.set_major_locator(mdates.HourLocator(interval=1))
            axes[i].tick_params(axis='x', rotation=45, labelsize=8)
            
            # Set consistent X-axis limits for the full 6-hour interval
            axes[i].set_xlim(interval_start, interval_end)
            
        else:
            axes[i].text(0.5, 0.5, 'No data for this interval', 
                        transform=axes[i].transAxes, ha='center', va='center')
            axes[i].set_title(f'6-Hour Interval {i+1}: {interval_start.strftime("%Y-%m-%d %H:%M")} to {interval_end.strftime("%Y-%m-%d %H:%M")}')

    # Set x-label only for the bottom subplot
    axes[-1].set_xlabel('Date and Time (Pacific)', fontsize=12)

    # Create peak-to-bottom areas summary for the title
    peak_summary = ""
    if peak_to_bottom_areas:
        peak_summary = f"\nIdentified {len(peak_to_bottom_areas)} Peak-to-Bottom Areas:"
        target_column = 'Total Sum Smoothed 20min'  # This should match the column used for analysis
        for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
            peak_time = pivot_table.index[peak_idx]
            bottom_time = pivot_table.index[bottom_idx]
            peak_value = pivot_table[target_column].iloc[peak_idx]
            bottom_value = pivot_table[target_column].iloc[bottom_idx]
            duration_minutes = (bottom_time - peak_time).total_seconds() / 60
            peak_summary += f"\n  Area {i+1}: Peak {peak_time.strftime('%H:%M')} (val:{peak_value:.1f}) → Bottom {bottom_time.strftime('%H:%M')} (val:{bottom_value:.1f}) | Duration: {duration_minutes:.1f}min"
    else:
        peak_summary = "\nNo Peak-to-Bottom Areas Identified"

    # Overall title with target date info and peak-to-bottom summary
    fig.suptitle(f'Breakroom Activity: 6-Hour Intervals - {location.upper()}\nTarget Date: {target_date_obj.strftime("%Y-%m-%d")}{peak_summary}', 
                 fontsize=12, fontweight='bold', y=0.98)

    plt.tight_layout()
    
    # Save to PDF in casereports container at date folder level
    filename = f'{location}_{target_date_obj.strftime("%Y%m%d")}.pdf'
    date_folder = f"date_{target_date_obj.strftime('%Y%m%d')}"
    blob_path = f"{location}/{date_folder}/{filename}"
    
    # Save plot to memory buffer and upload to blob
    try:
        # Create container client for casereports
        account_url = "https://altacompvision.blob.core.windows.net/"
        reports_container_client = ContainerClient(account_url=account_url, container_name="casereports", credential=credential)
        
        # Save plot to memory buffer
        buffer = io.BytesIO()
        plt.savefig(buffer, format='pdf', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        
        # Upload to casereports container
        blob_client = reports_container_client.get_blob_client(blob_path)
        blob_client.upload_blob(buffer.getvalue(), overwrite=True)
        
        print(f"\n📊 PDF saved to casereports container: {blob_path}")
        print(f"Created {len(time_intervals)} subplots for target date: {target_date_obj}")
        
    except Exception as e:
        print(f"Error saving PDF to casereports container: {e}")
    finally:
        plt.close()  # Close the figure to free memory
        if 'buffer' in locals():
            buffer.close()
    
    return blob_path


def clear_existing_date_content(location, target_date_obj):
    """
    Clear existing content in the date folder before saving new content.
    
    Args:
        location: Location name for filtering
        target_date_obj: Date object for the target date
    """
    from azure.storage.blob import ContainerClient
    
    # Create container client for casereports
    account_url = "https://altacompvision.blob.core.windows.net/"
    reports_container_client = ContainerClient(account_url=account_url, container_name="casereports", credential=credential)
    
    # Create folder structure: location/date_YYYYMMDD/ 
    date_folder = f"date_{target_date_obj.strftime('%Y%m%d')}"
    date_folder_prefix = f"{location}/{date_folder}"
    
    # Check if date folder exists and clear its content if it does
    print(f"\nChecking for existing content in: {date_folder_prefix}/")
    try:
        existing_blobs = list(reports_container_client.list_blobs(name_starts_with=f"{date_folder_prefix}/"))
        if existing_blobs:
            print(f"Found {len(existing_blobs)} existing files. Clearing content...")
            for blob in existing_blobs:
                try:
                    blob_client = reports_container_client.get_blob_client(blob.name)
                    blob_client.delete_blob()
                    print(f"  Deleted: {blob.name}")
                except Exception as e:
                    print(f"  Error deleting {blob.name}: {e}")
            print("Content cleared successfully.")
        else:
            print("No existing content found.")
    except Exception as e:
        print(f"Error checking/clearing existing content: {e}")


def extract_and_organize_blobs(peak_to_bottom_areas, pivot_table, location, target_date_obj, sorted_blob_names, container_client):
    """
    Extract MP4 video blobs that correspond to peak-to-bottom intervals and organize them in casereports container.
    Clear existing content if the date folder already exists.
    
    Args:
        peak_to_bottom_areas: List of (peak_idx, bottom_idx) tuples
        pivot_table: DataFrame with timestamp index
        location: Location name for filtering
        target_date_obj: Date object for the target date
        sorted_blob_names: List of all available blob names (from peoplecount container)
        container_client: Azure container client for peoplecount (not used for video downloads)
    """
    import os
    import shutil
    from datetime import datetime
    import pytz
    from azure.storage.blob import ContainerClient
    import io
    
    if not peak_to_bottom_areas:
        print("No peak-to-bottom areas to process.")
        return
    
    # Create container clients
    account_url = "https://altacompvision.blob.core.windows.net/"
    
    # Container client for streamedvideo (source videos)
    video_container_name = "streamedvideo"
    video_container_client = ContainerClient(account_url=account_url, container_name=video_container_name, credential=credential)
    
    # Container client for casereports (destination)
    reports_container_name = "casereports"
    reports_container_client = ContainerClient(account_url=account_url, container_name=reports_container_name, credential=credential)
    
    # Get all MP4 blobs for the location (all cameras and categories)
    all_location_video_blobs = []
    try:
        video_blob_list = video_container_client.list_blobs()
        
        for blob in video_blob_list:
            if blob.name.startswith(f"{location}/") and blob.name.endswith('.mp4'):
                all_location_video_blobs.append(blob.name)
        
        print(f"Found {len(all_location_video_blobs)} total MP4 blobs for location {location}")
    except Exception as e:
        print(f"Error accessing streamedvideo container: {e}")
        return
    
    # Create folder structure: location/date_YYYYMMDD/ 
    date_folder = f"date_{target_date_obj.strftime('%Y%m%d')}"
    date_folder_prefix = f"{location}/{date_folder}"
    
    # Process each peak-to-bottom area
    for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
        area_num = i + 1
        peak_time = pivot_table.index[peak_idx]
        bottom_time = pivot_table.index[bottom_idx]
        
        # Create subfolder for this interval
        pacific_tz = pytz.timezone('America/Los_Angeles')
        utc_tz = pytz.timezone('UTC')
        
        peak_time_pacific = peak_time.astimezone(pacific_tz)
        bottom_time_pacific = bottom_time.astimezone(pacific_tz)
        
        # Create folder structure: location/date_YYYYMMDD/area_HHMM-HHMM/ (as blob path prefix)
        area_folder_name = f"area_{peak_time_pacific.strftime('%H%M')}-{bottom_time_pacific.strftime('%H%M')}"
        
        # Build the blob path prefix: location/date_YYYYMMDD/area_HHMM-HHMM/
        blob_path_prefix = f"{date_folder_prefix}/{area_folder_name}"
        
        print(f"\nProcessing Area {area_num}: {peak_time_pacific.strftime('%Y-%m-%d %H:%M')} to {bottom_time_pacific.strftime('%H:%M')} Pacific")
        print(f"Target blob path: {blob_path_prefix}/")
        
        # Convert times to UTC for blob filtering
        peak_time_utc = peak_time.astimezone(utc_tz)
        bottom_time_utc = bottom_time.astimezone(utc_tz)
        
        # Find MP4 blobs that start within this time interval
        matching_video_blobs = []
        
        for blob_name in all_location_video_blobs:
            # Extract timestamp from blob name
            match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', blob_name)
            if match:
                blob_timestamp_str = match.group(1)
                blob_timestamp_utc = datetime.strptime(blob_timestamp_str, "%Y-%m-%d_%H-%M-%S")
                blob_timestamp_utc = utc_tz.localize(blob_timestamp_utc)
                
                # Check if blob starts within the peak-to-bottom interval
                if peak_time_utc <= blob_timestamp_utc <= bottom_time_utc:
                    # Convert to Pacific time for organizing
                    blob_timestamp_pacific = blob_timestamp_utc.astimezone(pacific_tz)
                    matching_video_blobs.append((blob_name, blob_timestamp_utc, blob_timestamp_pacific))
        
        print(f"Found {len(matching_video_blobs)} MP4 blobs starting within this interval")
        
        # Organize blobs by camera/category for summary purposes
        camera_categories = {}
        for blob_name, blob_utc, blob_pacific in matching_video_blobs:
            # Extract camera/category from blob path
            path_parts = blob_name.split('/')
            if len(path_parts) >= 2:
                camera_category = path_parts[1]  # e.g., 'sort_line_1', 'break_1'
                
                if camera_category not in camera_categories:
                    camera_categories[camera_category] = []
                
                camera_categories[camera_category].append((blob_name, blob_utc, blob_pacific))
        
        # Upload MP4 videos organized by camera/category to the casereports container
        print(f"  Uploading {len(matching_video_blobs)} MP4 videos to casereports container...")
        
        # Process each camera category separately
        for camera_category, blobs in camera_categories.items():
            print(f"    Processing {camera_category}: {len(blobs)} videos")
            
            # Create camera-specific blob path: area_folder/camera_category/
            camera_blob_path_prefix = f"{blob_path_prefix}/{camera_category}"
            
            # Create manifest content for this camera category
            manifest_content = []
            manifest_content.append(f"Peak-to-Bottom Area - Video Files ({camera_category})\n")
            manifest_content.append(f"Time Range: {peak_time_pacific.strftime('%Y-%m-%d %H:%M:%S')} to {bottom_time_pacific.strftime('%Y-%m-%d %H:%M:%S')} Pacific\n")
            manifest_content.append(f"Location: {location}\n")
            manifest_content.append(f"Date: {target_date_obj.strftime('%Y-%m-%d')}\n")
            manifest_content.append(f"Camera/Category: {camera_category}\n")
            manifest_content.append(f"Total Videos: {len(blobs)}\n\n")
            manifest_content.append("Video Details:\n")
            manifest_content.append("Original Video Name | UTC Timestamp | Pacific Timestamp | New Filename | File Size\n")
            manifest_content.append("-" * 120 + "\n")
            
            for blob_name, blob_utc, blob_pacific in sorted(blobs, key=lambda x: x[1]):
                # Create new filename with Pacific timestamp
                original_filename = os.path.basename(blob_name)
                pacific_timestamp_str = blob_pacific.strftime('%Y%m%d_%H%M%S')
                # Keep the .mp4 extension and camera info
                name_parts = original_filename.replace('.mp4', '').split('_', 2)
                if len(name_parts) >= 3:
                    new_filename = f"{pacific_timestamp_str}_{name_parts[2]}.mp4"
                else:
                    new_filename = f"{pacific_timestamp_str}_{original_filename}"
                
                # Create blob path for the video file within camera folder
                video_blob_path = f"{camera_blob_path_prefix}/{new_filename}"
                
                # Download from streamedvideo and upload to casereports
                try:
                    # Download video data from streamedvideo container
                    video_blob_client = video_container_client.get_blob_client(blob_name)
                    blob_data = video_blob_client.download_blob().readall()
                    
                    # Upload to casereports container
                    reports_blob_client = reports_container_client.get_blob_client(video_blob_path)
                    reports_blob_client.upload_blob(blob_data, overwrite=True)
                    
                    file_size_mb = len(blob_data) / (1024 * 1024)
                    
                    # Add to manifest content
                    manifest_content.append(f"{blob_name} | {blob_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC | {blob_pacific.strftime('%Y-%m-%d %H:%M:%S')} Pacific | {new_filename} | {file_size_mb:.1f} MB\n")
                    
                    print(f"      Uploaded: {video_blob_path} ({file_size_mb:.1f} MB)")
                    
                except Exception as e:
                    print(f"      Error processing {blob_name}: {e}")
                    manifest_content.append(f"{blob_name} | {blob_utc.strftime('%Y-%m-%d %H:%M:%S')} UTC | {blob_pacific.strftime('%Y-%m-%d %H:%M:%S')} Pacific | ERROR: {e} | N/A\n")
            
            # Upload manifest file for this camera category to casereports container
            manifest_blob_path = f"{camera_blob_path_prefix}/video_manifest.txt"
            manifest_text = "".join(manifest_content)
            try:
                manifest_blob_client = reports_container_client.get_blob_client(manifest_blob_path)
                manifest_blob_client.upload_blob(manifest_text.encode('utf-8'), overwrite=True)
                print(f"      Uploaded manifest: {manifest_blob_path}")
            except Exception as e:
                print(f"      Error uploading manifest: {e}")
        
        # Create overall area summary manifest (lists all cameras)
        overall_manifest_content = []
        overall_manifest_content.append(f"Peak-to-Bottom Area - All Videos Summary\n")
        overall_manifest_content.append(f"Time Range: {peak_time_pacific.strftime('%Y-%m-%d %H:%M:%S')} to {bottom_time_pacific.strftime('%Y-%m-%d %H:%M:%S')} Pacific\n")
        overall_manifest_content.append(f"Location: {location}\n")
        overall_manifest_content.append(f"Date: {target_date_obj.strftime('%Y-%m-%d')}\n")
        overall_manifest_content.append(f"Total Videos: {len(matching_video_blobs)}\n\n")
        overall_manifest_content.append("Camera Categories:\n")
        for camera_category, blobs in camera_categories.items():
            overall_manifest_content.append(f"  {camera_category}: {len(blobs)} videos\n")
        overall_manifest_content.append(f"\nFolder Structure:\n")
        for camera_category in camera_categories.keys():
            overall_manifest_content.append(f"  {blob_path_prefix}/{camera_category}/\n")
        
        # Upload overall manifest file to casereports container
        overall_manifest_blob_path = f"{blob_path_prefix}/area_manifest.txt"
        overall_manifest_text = "".join(overall_manifest_content)
        try:
            overall_manifest_blob_client = reports_container_client.get_blob_client(overall_manifest_blob_path)
            overall_manifest_blob_client.upload_blob(overall_manifest_text.encode('utf-8'), overwrite=True)
            print(f"    Uploaded overall manifest: {overall_manifest_blob_path}")
        except Exception as e:
            print(f"    Error uploading overall manifest: {e}")
        
        # Create area summary file and upload to casereports container
        summary_blob_path = f"{blob_path_prefix}/area_summary.txt"
        
        target_column = 'Total Sum Smoothed 20min'
        peak_value = pivot_table[target_column].iloc[peak_idx]
        bottom_value = pivot_table[target_column].iloc[bottom_idx]
        duration_minutes = (bottom_time - peak_time).total_seconds() / 60
        
        summary_content = []
        summary_content.append(f"Peak-to-Bottom Area Summary - Video Files\n")
        summary_content.append("=" * 50 + "\n\n")
        summary_content.append(f"Location: {location}\n")
        summary_content.append(f"Target Date: {target_date_obj.strftime('%Y-%m-%d')}\n\n")
        summary_content.append(f"Time Range (Pacific):\n")
        summary_content.append(f"  Peak: {peak_time_pacific.strftime('%Y-%m-%d %H:%M:%S')}\n")
        summary_content.append(f"  Bottom: {bottom_time_pacific.strftime('%Y-%m-%d %H:%M:%S')}\n")
        summary_content.append(f"  Duration: {duration_minutes:.1f} minutes\n\n")
        summary_content.append(f"Time Range (UTC):\n")
        summary_content.append(f"  Peak: {peak_time_utc.strftime('%Y-%m-%d %H:%M:%S')}\n")
        summary_content.append(f"  Bottom: {bottom_time_utc.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        summary_content.append(f"Activity Values:\n")
        summary_content.append(f"  Peak Value: {peak_value:.2f}\n")
        summary_content.append(f"  Bottom Value: {bottom_value:.2f}\n")
        summary_content.append(f"  Activity Drop: {peak_value - bottom_value:.2f}\n\n")
        summary_content.append(f"Video Camera Categories:\n")
        total_videos = 0
        for camera_category, blobs in camera_categories.items():
            summary_content.append(f"  {camera_category}: {len(blobs)} videos\n")
            total_videos += len(blobs)
        summary_content.append(f"\nTotal Videos: {total_videos}\n")
        summary_content.append(f"Source Container: streamedvideo\n")
        summary_content.append(f"Destination Container: casereports\n")
        summary_content.append(f"Blob Path: {blob_path_prefix}/\n")
        
        # Upload summary file to casereports container
        summary_text = "".join(summary_content)
        try:
            summary_blob_client = reports_container_client.get_blob_client(summary_blob_path)
            summary_blob_client.upload_blob(summary_text.encode('utf-8'), overwrite=True)
            print(f"    Uploaded summary: {summary_blob_path}")
        except Exception as e:
            print(f"    Error uploading summary: {e}")
        
        print(f"  Total MP4 videos organized: {len(matching_video_blobs)}")

    print(f"\n✅ MP4 video extraction and organization complete!")
    print(f"All video files uploaded to casereports container")
    print(f"Blob path structure: location/date_YYYYMMDD/area_HHMM-HHMM/")


# Clear existing date content before saving new files
print("\n" + "="*60)
print("CLEARING EXISTING DATE CONTENT")
print("="*60)

try:
    clear_existing_date_content(args.location, target_date_obj)
    print(f"✅ Successfully cleared existing content for date: {target_date_obj}")
except Exception as e:
    print(f"❌ Error clearing existing content: {e}")

# Generate the plot at the end of the script
print("\n" + "="*60)
print("GENERATING 6-HOUR INTERVAL PLOTS")
print("="*60)

try:
    plot_file = generate_interval_plots(pivot_table, peak_to_bottom_areas, args.location, target_date_obj)
    print(f"✅ Successfully generated plot: {plot_file}")
except Exception as e:
    print(f"❌ Error generating plot: {e}")

# Extract and organize MP4 video blobs for peak-to-bottom areas
print("\n" + "="*60)
print("EXTRACTING AND ORGANIZING MP4 VIDEOS")
print("="*60)

try:
    extract_and_organize_blobs(peak_to_bottom_areas, pivot_table, args.location, target_date_obj, sorted_blob_names, container_client)
    print(f"✅ Successfully extracted and organized MP4 videos for {len(peak_to_bottom_areas)} peak-to-bottom areas")
except Exception as e:
    print(f"❌ Error extracting and organizing MP4 videos: {e}")
    exit(1)  # Exit with error code if video processing fails

# Create completion flag/manifest file to indicate successful processing
print("\n" + "="*60)
print("CREATING COMPLETION MANIFEST")
print("="*60)

try:
    from azure.storage.blob import ContainerClient
    from datetime import datetime
    
    # Create container client for casereports
    account_url = "https://altacompvision.blob.core.windows.net/"
    reports_container_client = ContainerClient(account_url=account_url, container_name="casereports", credential=credential)
    
    # Create completion manifest content
    completion_time = datetime.now()
    date_folder = f"date_{target_date_obj.strftime('%Y%m%d')}"
    
    manifest_content = []
    manifest_content.append(f"BREAKROOM ANALYSIS COMPLETION MANIFEST\n")
    manifest_content.append("=" * 50 + "\n\n")
    manifest_content.append(f"Location: {args.location}\n")
    manifest_content.append(f"Target Date: {target_date_obj.strftime('%Y-%m-%d')}\n")
    manifest_content.append(f"Processing Completed: {completion_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    manifest_content.append(f"Script Version: identify_intervals.py\n\n")
    
    manifest_content.append(f"PROCESSING SUMMARY:\n")
    manifest_content.append(f"Peak-to-Bottom Areas Found: {len(peak_to_bottom_areas)}\n")
    manifest_content.append(f"PDF Report Generated: {args.location}_{target_date_obj.strftime('%Y%m%d')}.pdf\n")
    manifest_content.append(f"Video Processing Completed: Yes\n")
    manifest_content.append(f"Folder Structure: {args.location}/{date_folder}/\n\n")
    
    if peak_to_bottom_areas:
        manifest_content.append(f"PEAK-TO-BOTTOM AREAS DETAILS:\n")
        target_column = 'Total Sum Smoothed 20min'
        for i, (peak_idx, bottom_idx) in enumerate(peak_to_bottom_areas):
            peak_time = pivot_table.index[peak_idx]
            bottom_time = pivot_table.index[bottom_idx]
            peak_value = pivot_table[target_column].iloc[peak_idx]
            bottom_value = pivot_table[target_column].iloc[bottom_idx]
            duration_minutes = (bottom_time - peak_time).total_seconds() / 60
            
            # Convert to Pacific time for display
            pacific_tz = pytz.timezone('America/Los_Angeles')
            peak_time_pacific = peak_time.astimezone(pacific_tz)
            bottom_time_pacific = bottom_time.astimezone(pacific_tz)
            
            manifest_content.append(f"  Area {i+1}:\n")
            manifest_content.append(f"    Time Range: {peak_time_pacific.strftime('%H:%M')} to {bottom_time_pacific.strftime('%H:%M')} Pacific\n")
            manifest_content.append(f"    Duration: {duration_minutes:.1f} minutes\n")
            manifest_content.append(f"    Peak Value: {peak_value:.2f}\n")
            manifest_content.append(f"    Bottom Value: {bottom_value:.2f}\n")
            manifest_content.append(f"    Activity Drop: {peak_value - bottom_value:.2f}\n")
            manifest_content.append(f"    Folder: area_{peak_time_pacific.strftime('%H%M')}-{bottom_time_pacific.strftime('%H%M')}/\n\n")
    else:
        manifest_content.append(f"PEAK-TO-BOTTOM AREAS: None found\n\n")
    
    manifest_content.append(f"STATUS: COMPLETED SUCCESSFULLY\n")
    manifest_content.append(f"This file indicates that processing for {args.location} on {target_date_obj.strftime('%Y-%m-%d')} has been completed.\n")
    manifest_content.append(f"Shell scripts can check for this file to skip reprocessing.\n")
    
    # Save completion manifest at the date folder level
    completion_manifest_blob_path = f"{args.location}/{date_folder}/PROCESSING_COMPLETE.txt"
    completion_manifest_text = "".join(manifest_content)
    
    completion_blob_client = reports_container_client.get_blob_client(completion_manifest_blob_path)
    completion_blob_client.upload_blob(completion_manifest_text.encode('utf-8'), overwrite=True)
    
    print(f"✅ Completion manifest created: {completion_manifest_blob_path}")
    print(f"📋 Shell scripts can check for this file to detect completed processing")
    
except Exception as e:
    print(f"❌ Error creating completion manifest: {e}")
    # Don't exit with error here - the main processing was successful

print(f"\n🎉 ALL PROCESSING COMPLETED SUCCESSFULLY!")
print(f"Location: {args.location}")
print(f"Date: {target_date_obj.strftime('%Y-%m-%d')}")
print(f"Peak-to-Bottom Areas: {len(peak_to_bottom_areas)}")
print(f"Files saved to: casereports/{args.location}/{date_folder}/")
print(f"Completion flag: PROCESSING_COMPLETE.txt")