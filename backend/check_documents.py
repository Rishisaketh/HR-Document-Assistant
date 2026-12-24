
from vector_database import collection

# Remove the old Arun Kumar sample document
collection.delete(
    where={"filename": "sample_employee.docx"}
)

print("Old sample document removed from ChromaDB.")
print("Remaining chunks:", collection.count())
