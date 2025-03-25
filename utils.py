"""
Utility functions for Titanic Survival Prediction
"""

import os


def check_required_files(*files):
    """
    Check if all required files exist
    
    Args:
        *files: Variable number of file paths
        
    Returns:
        bool: True if all files exist
    """
    for file_path in files:
        if not os.path.exists(file_path):
            print(f"Error: Required file '{file_path}' not found!")
            return False
    return True


def print_section(title):
    """
    Print a formatted section header
    
    Args:
        title: Section title
    """
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def get_project_summary():
    """
    Get summary of the project
    
    Returns:
        Dictionary with project information
    """
    summary = {
        'name': 'Titanic Survival Prediction',
        'type': 'Binary Classification',
        'algorithms': ['Logistic Regression', 'Random Forest', 'Gradient Boosting'],
        'best_accuracy': 0.8324
    }
    return summary


if __name__ == "__main__":
    summary = get_project_summary()
    print("Project:", summary['name'])
    print("Type:", summary['type'])
    print("Algorithms:", ', '.join(summary['algorithms']))
    print(f"Best Accuracy: {summary['best_accuracy']*100:.2f}%")
