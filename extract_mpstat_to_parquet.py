#!/usr/bin/env python3
import os
import sys
import gzip
import re
import argparse

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def parse_line(parts):
    """
    Parses a single line of mpstat output.
    Returns:
        (is_header, time_local, cpu, float_values) or None if invalid or cannot be parsed.
    """
    if len(parts) < 2:
        return None
        
    # Check if we have an AM/PM time indicator (e.g. '04:31:06 AM')
    has_ampm = parts[1] in ('AM', 'PM', 'am', 'pm')
    
    if has_ampm:
        if len(parts) < 3:
            return None
        is_header = (parts[2] == 'CPU')
        time_local = f"{parts[0]} {parts[1]}"
        cpu = parts[2]
        numeric_parts = parts[3:]
    else:
        is_header = (parts[1] == 'CPU')
        time_local = parts[0]
        cpu = parts[1]
        numeric_parts = parts[2:]
        
    # Standard mpstat has exactly 10 metric columns:
    # %usr, %nice, %sys, %iowait, %irq, %soft, %steal, %guest, %gnice, %idle
    if not is_header and len(numeric_parts) != 10:
        return None
        
    return is_header, time_local, cpu, numeric_parts


def extract_mpstat_data_wide(filepath):
    """
    Reads and parses a gzipped or plain mpstat file.
    Groups metrics by timestamp to return a pivoted (wide) representation:
    One row per unique timestamp, with metric columns for each CPU.
    """
    # map: timestamp -> { 'time_local': str, 'cpus': { cpu_id: { metric: float } } }
    timestamp_map = {}
    unique_cpus = set()
    
    current_timestamp = None
    open_func = gzip.open if filepath.endswith('.gz') else open
    mode = 'rt' if filepath.endswith('.gz') else 'r'
    
    metrics_keys = ['usr', 'nice', 'sys', 'iowait', 'irq', 'soft', 'steal', 'guest', 'gnice', 'idle']
    
    with open_func(filepath, mode) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
                
            # Parse block timestamp
            if line.startswith('time:'):
                try:
                    current_timestamp = int(line.split()[1])
                except (ValueError, IndexError):
                    pass
                continue
                
            # Skip overall system info header
            if line.startswith('Linux'):
                continue
                
            parts = line.split()
            parsed = parse_line(parts)
            if not parsed:
                continue
                
            is_header, time_local, cpu, numeric_parts = parsed
            
            # If it's a header line, skip it
            if is_header:
                continue
                
            # We must have a valid timestamp to assign to these metrics
            if current_timestamp is None:
                continue
                
            # Verify parts[0] is formatted as a time string HH:MM:SS
            if not re.match(r'^\d{2}:\d{2}:\d{2}$', parts[0]):
                continue
                
            try:
                # Convert the metric strings to floats
                metrics_dict = {
                    'usr': float(numeric_parts[0]),
                    'nice': float(numeric_parts[1]),
                    'sys': float(numeric_parts[2]),
                    'iowait': float(numeric_parts[3]),
                    'irq': float(numeric_parts[4]),
                    'soft': float(numeric_parts[5]),
                    'steal': float(numeric_parts[6]),
                    'guest': float(numeric_parts[7]),
                    'gnice': float(numeric_parts[8]),
                    'idle': float(numeric_parts[9]),
                    
                }
                
                if current_timestamp not in timestamp_map:
                    timestamp_map[current_timestamp] = {
                        'time_local': time_local,
                        'cpus': {}
                    }
                    
                timestamp_map[current_timestamp]['cpus'][cpu] = metrics_dict
                unique_cpus.add(cpu)
                
            except ValueError:
                # Skip if float parsing fails
                continue
                
    return timestamp_map, unique_cpus


def cpu_sort_key(cpu_name):
    """
    Sort key to order CPUs: 'all' first, then numeric CPUs sorted numerically, 
    and any other non-numeric CPU names alphabetically.
    """
    if cpu_name == 'all':
        return (-1, 0)
    try:
        return (0, int(cpu_name))
    except ValueError:
        return (1, cpu_name)


def write_parquet_wide(timestamp_map, unique_cpus, output_path):
    """
    Transforms the timestamp map into a wide PyArrow Table and writes to Parquet.
    """
    if not HAS_PYARROW:
        print("Error: The 'pyarrow' package is required but not installed.", file=sys.stderr)
        print("Please install it first using: pip install pyarrow", file=sys.stderr)
        sys.exit(1)
        
    sorted_cpus = sorted(list(unique_cpus), key=cpu_sort_key)
    metrics_keys = ['usr', 'nice', 'sys', 'iowait', 'irq', 'soft', 'steal', 'guest', 'gnice', 'idle']
    
    # 1. Build Schema
    schema_fields = [
        ('timestamp', pa.int64()),
        ('time_local', pa.string())
    ]
    for cpu in sorted_cpus:
        for metric in metrics_keys:
            schema_fields.append((f"{metric}_{cpu}", pa.float32()))
            
    schema = pa.schema(schema_fields)
    
    # 2. Build Column Data
    column_data = {
        'timestamp': [],
        'time_local': []
    }
    for cpu in sorted_cpus:
        for metric in metrics_keys:
            column_data[f"{metric}_{cpu}"] = []
            
    # Sort by timestamp to ensure chronological output
    sorted_timestamps = sorted(timestamp_map.keys())
    for ts in sorted_timestamps:
        ts_info = timestamp_map[ts]
        column_data['timestamp'].append(ts)
        column_data['time_local'].append(ts_info['time_local'])
        
        for cpu in sorted_cpus:
            cpu_metrics = ts_info['cpus'].get(cpu)
            for metric in metrics_keys:
                val = cpu_metrics[metric] if cpu_metrics is not None else None
                column_data[f"{metric}_{cpu}"].append(val)
                
    # 3. Create PyArrow Arrays and Table
    arrays = [
        pa.array(column_data['timestamp'], type=pa.int64()),
        pa.array(column_data['time_local'], type=pa.string())
    ]
    for cpu in sorted_cpus:
        for metric in metrics_keys:
            arrays.append(pa.array(column_data[f"{metric}_{cpu}"], type=pa.float32()))
            
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, output_path, compression='snappy')
    
    print(f"Successfully wrote pivoted wide table with {len(table)} rows and {len(schema)} columns to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract timeseries metrics from mpstat output files (raw or gzipped) and write to pivoted wide Parquet format."
    )
    parser.add_argument("input_file", help="Path to the input mpstat file (e.g., .gz or .log)")
    parser.add_argument(
        "-o", "--output",
        help="Path to the output parquet file. If omitted, uses the input filename with .parquet extension."
    )
    
    args = parser.parse_args()
    
    input_path = args.input_file
    if not os.path.exists(input_path):
        print(f"Error: Input file does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)
        
    output_path = args.output
    if not output_path:
        # Determine default output path
        base, ext = os.path.splitext(input_path)
        if ext == '.gz':
            base, ext = os.path.splitext(base)
        output_path = base + ".parquet"
        
    print(f"Parsing mpstat file (pivoting cpus): {input_path} ...")
    timestamp_map, unique_cpus = extract_mpstat_data_wide(input_path)
    row_count = len(timestamp_map)
    print(f"Extracted {row_count} unique timestamp rows for {len(unique_cpus)} CPUs.")
    
    if row_count == 0:
        print("Warning: No data rows were extracted from the input file. Output parquet file will not be written.", file=sys.stderr)
        sys.exit(1)
        
    print(f"Writing wide table to Parquet: {output_path} ...")
    write_parquet_wide(timestamp_map, unique_cpus, output_path)


if __name__ == "__main__":
    main()
