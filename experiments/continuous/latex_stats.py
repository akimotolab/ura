"""Formatting and Wilcoxon helpers shared by the LaTeX statistics tables."""
import numpy as np
from scipy.stats import wilcoxon


def format_value(value, iqr=None):
    """Format a value in scientific notation (X.XXE±X)"""
    if value == 0:
        return "0.00E+0"

    exp = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10 ** exp)

    # Format the exponent with sign
    if exp >= 0:
        exp_str = f"+{exp}"
    else:
        exp_str = f"{exp}"

    return f"{mantissa:.2f}E{exp_str}"

def format_entry(median, iqr, is_upper_accuracy=False):
    """Format a table entry as 'median (iqr)' with optional bolding"""
    med_str = format_value(median)
    iqr_str = format_value(iqr)

    # Check if this should be bolded (only for upper accuracy)
    if is_upper_accuracy:
        # Bold the whole thing if median is 1e-6 and iqr is 0
        if abs(median - 1e-6) < 1e-10 and abs(iqr) < 1e-10:
            return f"\\textbf{{{med_str} ({iqr_str})}}"
        # Bold only median if median is 1e-6 and iqr != 0
        elif abs(median - 1e-6) < 1e-10:
            return f"\\textbf{{{med_str}}} ({iqr_str})"

    return f"{med_str} ({iqr_str})"

def check_upper_success(median, iqr):
    """Check if upper level is successful (median is 1e-6 and iqr is 0)"""
    return abs(median - 1e-6) < 1e-10 and abs(iqr) < 1e-10

def check_upper_median_success(median):
    """Check if upper level median is 1e-6 (regardless of iqr)"""
    return abs(median - 1e-6) < 1e-10

def wilcoxon_compare(data_ours, data_other, alpha=0.05):
    """
    Perform Wilcoxon test comparing ours vs other.
    Returns '<', '>', '=', or '' (empty if conditions not met)
    """
    try:
        # Ensure same length
        min_len = min(len(data_ours), len(data_other))
        data_ours = data_ours[:min_len]
        data_other = data_other[:min_len]

        # Perform test
        stat, p_value = wilcoxon(data_ours, data_other, alternative='two-sided')

        # Check significance
        if p_value > alpha:
            return '='

        # Determine direction
        mean_ours = np.mean(data_ours)
        mean_other = np.mean(data_other)

        if mean_other > mean_ours:
            return '>'
        elif mean_other < mean_ours:
            return '<'
        else:
            return '='
    except:
        return ''

