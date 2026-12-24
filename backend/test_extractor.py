from information_extractor import extract_employee_information
import json

# Sample employee document text for testing
sample_text = """
            Employee Name: Rishi Saketh
            Email: ryrryry@gmail.com
            Phone: 356563653635
            Designation: Senior Software Developer
            Qualification: B.Tech
            Experiance: 3 years 
"""

# Extract employee information using Ollama

result = extract_employee_information(sample_text)

print("extracted employee information: ")
print(json.dumps(result, indent=4))