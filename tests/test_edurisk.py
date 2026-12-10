# Unit tests for verification
import pytest
from utils.entities import StudentRecord
from models.classifiers import RandomForestModel

def test_student_record_encapsulation():
    # 1. Create a valid record using the NEW signature
    student = StudentRecord(
        age=20, 
        admission_grade=126.1, 
        first_sem_grade=12.3, 
        second_sem_grade=12.2, 
        fees_up_to_date=1
    )
    
    # 2. Test valid feature extraction
    assert student.features["Age at enrollment"] == 20
    assert student.features["Curricular units 1st sem (grade)"] == 12.3
    assert student.features["Tuition fees up to date"] == 1

    # 3. Test that invalid data raises a ValueError
    import pytest
    with pytest.raises(ValueError, match="Age .* is outside valid range"):
        StudentRecord(
            age=12,  # Invalid (too young)
            admission_grade=126.1, 
            first_sem_grade=12.3, 
            second_sem_grade=12.2, 
            fees_up_to_date=1
        )
    
    with pytest.raises(ValueError, match="First semester grade must be between"):
        StudentRecord(
            age=20, 
            admission_grade=126.1, 
            first_sem_grade=25.0,  # Invalid (too high)
            second_sem_grade=12.2, 
            fees_up_to_date=1
        )