import json
import re
from typing import List, Dict
from dataclasses import dataclass, asdict


@dataclass
class CourseChunk:
    """RAG sistemi için ders bilgisi chunk'ı"""
    chunk_id: str
    department: str
    course_code: str
    course_name: str
    semester: int
    type: str
    ects: int
    chunk_type: str  # 'overview', 'objectives', 'topics', 'outcomes'
    content: str
    metadata: Dict


class CourseDataProcessor:
    """
    Scrape edilmiş ders verilerini RAG sistemi için işler ve chunk'lara böler.
    """

    def __init__(self, json_file='iue_engineering_courses.json'):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)

        self.processed_chunks = []

    def clean_text(self, text):
        """Metni temizler ve normalize eder"""
        if not text:
            return ""

        # HTML etiketlerini temizle
        text = re.sub(r'<[^>]+>', '', text)

        # Fazla boşlukları temizle
        text = re.sub(r'\s+', ' ', text)

        # Başta ve sonda boşluk temizle
        text = text.strip()

        return text

    def create_overview_chunk(self, course, dept_name):
        """Ders için genel bakış chunk'ı oluşturur"""
        content_parts = [
            f"Course: {course['course_name']} ({course['course_code']})",
            f"Department: {dept_name}",
            f"Type: {course['type']}",
            f"ECTS: {course['ects']}",
            f"Credits: {course['local_credits']}",
            f"Hours: {course['theory_hours']} theory + {course['lab_hours']} lab"
        ]

        if course.get('semester'):
            content_parts.append(f"Semester: {course['semester']}")

        if course.get('prerequisite'):
            content_parts.append(f"Prerequisite: {course['prerequisite']}")

        content = "\n".join(content_parts)

        chunk = CourseChunk(
            chunk_id=f"{course['course_code']}_overview",
            department=dept_name,
            course_code=course['course_code'],
            course_name=course['course_name'],
            semester=course.get('semester'),
            type=course['type'],
            ects=course['ects'],
            chunk_type='overview',
            content=self.clean_text(content),
            metadata={
                'local_credits': course['local_credits'],
                'theory_hours': course['theory_hours'],
                'lab_hours': course['lab_hours'],
                'prerequisite': course.get('prerequisite')
            }
        )

        return chunk

    def create_objectives_chunk(self, course, dept_name):
        """Ders hedefleri chunk'ı oluşturur"""
        objectives = course.get('objectives', '')
        description = course.get('description', '')

        if not objectives and not description:
            return None

        content_parts = [
            f"Course: {course['course_name']} ({course['course_code']})"
        ]

        if objectives:
            content_parts.append(f"Objectives: {objectives}")

        if description:
            content_parts.append(f"Description: {description}")

        content = "\n\n".join(content_parts)

        chunk = CourseChunk(
            chunk_id=f"{course['course_code']}_objectives",
            department=dept_name,
            course_code=course['course_code'],
            course_name=course['course_name'],
            semester=course.get('semester'),
            type=course['type'],
            ects=course['ects'],
            chunk_type='objectives',
            content=self.clean_text(content),
            metadata={}
        )

        return chunk

    def create_topics_chunk(self, course, dept_name):
        """Haftalık konular chunk'ı oluşturur"""
        topics = course.get('weekly_topics', [])

        if not topics:
            return None

        content_parts = [
            f"Course: {course['course_name']} ({course['course_code']})",
            "Weekly Topics:"
        ]

        for topic_info in topics:
            week = topic_info.get('week', '')
            topic = topic_info.get('topic', '')
            if topic:
                content_parts.append(f"Week {week}: {topic}")

        content = "\n".join(content_parts)

        chunk = CourseChunk(
            chunk_id=f"{course['course_code']}_topics",
            department=dept_name,
            course_code=course['course_code'],
            course_name=course['course_name'],
            semester=course.get('semester'),
            type=course['type'],
            ects=course['ects'],
            chunk_type='topics',
            content=self.clean_text(content),
            metadata={'num_weeks': len(topics)}
        )

        return chunk

    def create_outcomes_chunk(self, course, dept_name):
        """Öğrenme çıktıları chunk'ı oluşturur"""
        outcomes = course.get('learning_outcomes', [])

        if not outcomes:
            return None

        content_parts = [
            f"Course: {course['course_name']} ({course['course_code']})",
            "Learning Outcomes:"
        ]

        for i, outcome in enumerate(outcomes, 1):
            content_parts.append(f"{i}. {outcome}")

        content = "\n".join(content_parts)

        chunk = CourseChunk(
            chunk_id=f"{course['course_code']}_outcomes",
            department=dept_name,
            course_code=course['course_code'],
            course_name=course['course_name'],
            semester=course.get('semester'),
            type=course['type'],
            ects=course['ects'],
            chunk_type='outcomes',
            content=self.clean_text(content),
            metadata={'num_outcomes': len(outcomes)}
        )

        return chunk

    def process_course(self, course, dept_name):
        """Bir dersi tüm chunk'larına böler"""
        chunks = []

        # Her ders için mutlaka overview chunk'ı oluştur
        overview = self.create_overview_chunk(course, dept_name)
        chunks.append(overview)

        # Diğer chunk'ları varsa oluştur
        objectives = self.create_objectives_chunk(course, dept_name)
        if objectives:
            chunks.append(objectives)

        topics = self.create_topics_chunk(course, dept_name)
        if topics:
            chunks.append(topics)

        outcomes = self.create_outcomes_chunk(course, dept_name)
        if outcomes:
            chunks.append(outcomes)

        return chunks

    def process_all_courses(self):
        """Tüm dersleri işler ve chunk'lara böler"""
        all_chunks = []

        for dept_key, dept_data in self.raw_data.items():
            dept_name = dept_data['department_name']
            print(f"\nProcessing {dept_name}...")

            for course in dept_data['courses']:
                chunks = self.process_course(course, dept_name)
                all_chunks.extend(chunks)

            print(f"  Created {len([c for c in all_chunks if c.department == dept_name])} chunks")

        self.processed_chunks = all_chunks
        return all_chunks

    def save_chunks(self, filename='processed_chunks.json'):
        """Chunk'ları JSON olarak kaydeder"""
        chunks_dict = [asdict(chunk) for chunk in self.processed_chunks]

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(chunks_dict, f, ensure_ascii=False, indent=2)

        print(f"\n✓ Saved {len(chunks_dict)} chunks to {filename}")

    def get_statistics(self):
        """İşlenmiş verinin istatistiklerini gösterir"""
        print("\n" + "=" * 60)
        print("PROCESSED DATA STATISTICS")
        print("=" * 60)

        # Bölüm bazında istatistik
        dept_stats = {}
        for chunk in self.processed_chunks:
            dept = chunk.department
            if dept not in dept_stats:
                dept_stats[dept] = {
                    'total': 0,
                    'overview': 0,
                    'objectives': 0,
                    'topics': 0,
                    'outcomes': 0
                }
            dept_stats[dept]['total'] += 1
            dept_stats[dept][chunk.chunk_type] += 1

        for dept, stats in dept_stats.items():
            print(f"\n{dept}:")
            print(f"  Total chunks: {stats['total']}")
            print(f"  Overview: {stats['overview']}")
            print(f"  Objectives: {stats['objectives']}")
            print(f"  Topics: {stats['topics']}")
            print(f"  Outcomes: {stats['outcomes']}")

        print(f"\nTotal chunks across all departments: {len(self.processed_chunks)}")

        # Ortalama chunk uzunluğu
        avg_length = sum(len(c.content) for c in self.processed_chunks) / len(self.processed_chunks)
        print(f"Average chunk length: {avg_length:.0f} characters")

    def search_chunks(self, query, limit=5):
        """Basit keyword-based arama (embedding öncesi test için)"""
        query_lower = query.lower()
        results = []

        for chunk in self.processed_chunks:
            content_lower = chunk.content.lower()
            if query_lower in content_lower or query_lower in chunk.course_name.lower():
                results.append(chunk)

        return results[:limit]


# KULLANIM ÖRNEĞİ
if __name__ == "__main__":
    # 1. Veriyi yükle ve işle
    processor = CourseDataProcessor('../data/iue_engineering_courses.json')

    # 2. Tüm dersleri chunk'lara böl
    chunks = processor.process_all_courses()

    # 3. İstatistikleri göster
    processor.get_statistics()

    # 4. Chunk'ları kaydet
    processor.save_chunks('processed_chunks.json')

    # 5. Test arama (embedding öncesi)
    print("\n" + "=" * 60)
    print("TEST SEARCH: 'machine learning'")
    print("=" * 60)
    results = processor.search_chunks('machine learning', limit=3)
    for i, chunk in enumerate(results, 1):
        print(f"\n{i}. {chunk.course_code} - {chunk.course_name}")
        print(f"   Department: {chunk.department}")
        print(f"   Type: {chunk.chunk_type}")
        print(f"   Content preview: {chunk.content[:200]}...")

    print("\n✓ Processing completed successfully!")