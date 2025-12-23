import requests
from bs4 import BeautifulSoup
import json
import time
from urllib.parse import urljoin
import re


class IUECourseScraper:
    """
    İzmir Ekonomi Üniversitesi Mühendislik Fakültesi Ders Bilgileri Scraper (2020-2024)
    """

    def __init__(self):
        self.base_url = "https://ects.ieu.edu.tr/new/"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        # Bölüm tanımlamaları - DOĞRU PARAMETRELERLE
        self.departments = {
            'software_engineering': {
                'name': 'Software Engineering',
                'code': 'se.cs.ieu.edu.tr',
                'curr_type': 'before_2025'
            },
            'computer_engineering': {
                'name': 'Computer Engineering',
                'code': 'ce.cs.ieu.edu.tr',
                'curr_type': '2020'
            },
            'electrical_electronics': {
                'name': 'Electrical and Electronics Engineering',
                'code': 'ete.cs.ieu.edu.tr',  # DÜZELTME: ete.cs.ieu.edu.tr
                'curr_type': '2020'  # DÜZELTME: 2020 kullanıyor
            },
            'industrial_engineering': {
                'name': 'Industrial Engineering',
                'code': 'is.cs.ieu.edu.tr',  # DÜZELTME: is.cs.ieu.edu.tr
                'curr_type': '2020'  # DÜZELTME: 2020 kullanıyor
            }
        }

    def get_curriculum_page(self, department_key):
        """Bir bölümün müfredat sayfasını çeker"""
        dept = self.departments[department_key]

        # Farklı bölümler için farklı URL formatları
        if dept['curr_type'] == 'before_2025':
            url = f"{self.base_url}akademik.php?section={dept['code']}&sid=curr_before_2025&lang=en"
        else:
            url = f"{self.base_url}akademik.php?section={dept['code']}&sid=curr_before2020&lang=en"

        print(f"Fetching: {url}")

        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.content, 'html.parser')
        except Exception as e:
            print(f"Error fetching curriculum for {dept['name']}: {e}")
            return None

    def parse_curriculum_table(self, soup, department_name, dept_code, curr_type):
        """Müfredat tablosundan ders bilgilerini çıkarır"""
        courses = []

        # Tüm tabloları bul
        all_tables = soup.find_all('table')

        for table in all_tables:
            # Tablo satırlarını al
            rows = table.find_all('tr')
            if len(rows) < 3:  # En az 3 satır olmalı (başlık satırı, header, veri)
                continue

            # İLK SATIR: Semester başlığı (ör: "1. Year Fall Semester")
            first_row_text = rows[0].get_text(strip=True)

            current_semester = None
            current_type = "Mandatory"

            # Semester bilgisini çıkar
            if 'Year' in first_row_text and ('Fall' in first_row_text or 'Spring' in first_row_text):
                semester_match = re.search(r'(\d+)\.\s*Year\s*(Fall|Spring)', first_row_text)
                if semester_match:
                    year = int(semester_match.group(1))
                    term = 1 if semester_match.group(2) == 'Fall' else 2
                    current_semester = (year - 1) * 2 + term
                    current_type = "Mandatory"
            elif 'Elective' in first_row_text:
                current_type = "Elective"
                current_semester = None
            else:
                # Bu tablo ders tablosu değil
                continue

            # İKİNCİ SATIR: Header satırı (Code, Pre., Course Name, ...)
            header_cells = rows[1].find_all(['th', 'td'])
            headers = [h.get_text(strip=True) for h in header_cells]

            # "Code" içermeyen tabloyu atla
            if 'Code' not in headers:
                continue

            # ÜÇÜNCÜ SATIRDAN İTİBAREN: Veri satırları
            for row in rows[2:]:
                cells = row.find_all('td')
                if len(cells) < 7:  # En az 7 sütun olmalı
                    continue

                # Link varsa course code'u çıkar
                code_cell = cells[0]
                link = code_cell.find('a')

                if link and link.get('href'):
                    course_code = code_cell.get_text(strip=True)

                    # Sütun sırası: Code, Pre., Course Name, Theory, Lab, Local Credits, ECTS
                    pre_text = cells[1].get_text(strip=True)
                    course_name = cells[2].get_text(strip=True)

                    try:
                        theory = int(cells[3].get_text(strip=True))
                    except:
                        theory = 0

                    try:
                        lab = int(cells[4].get_text(strip=True))
                    except:
                        lab = 0

                    try:
                        local_credits = int(cells[5].get_text(strip=True))
                    except:
                        local_credits = 0

                    try:
                        ects = int(cells[6].get_text(strip=True))
                    except:
                        ects = 0

                    # Ders detay linkini al
                    detail_link = urljoin(self.base_url, link.get('href'))

                    course_info = {
                        'department': department_name,
                        'course_code': course_code,
                        'course_name': course_name,
                        'semester': current_semester,
                        'type': current_type,
                        'ects': ects,
                        'local_credits': local_credits,
                        'theory_hours': theory,
                        'lab_hours': lab,
                        'prerequisite': pre_text if pre_text else None,
                        'detail_link': detail_link
                    }

                    courses.append(course_info)

        return courses

    def get_course_details(self, course_url):
        """Bir dersin detay sayfasından ek bilgileri çeker - İYİLEŞTİRİLMİŞ VERSİYON"""
        try:
            response = self.session.get(course_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            details = {
                'objectives': '',
                'description': '',
                'learning_outcomes': [],
                'weekly_topics': []
            }

            # Tüm tabloları al
            all_tables = soup.find_all('table')

            # 1. OBJECTIVES - "Objective" başlığını ara
            for table in all_tables:
                rows = table.find_all('tr')
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) >= 2:
                        header = cells[0].get_text(strip=True)
                        if 'Objective' in header:
                            content = cells[1].get_text(strip=True)
                            # "Learning Outcomes" kısmına kadar al
                            if 'Learning Outcomes' in content:
                                content = content.split('Learning Outcomes')[0]
                            details['objectives'] = content.strip()
                            break

            # 2. COURSE DESCRIPTION - "Course Description" başlığını ara
            for table in all_tables:
                rows = table.find_all('tr')
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) >= 2:
                        header = cells[0].get_text(strip=True)
                        if 'Course Description' in header or header == 'Description':
                            content = cells[1].get_text(strip=True)
                            # "Related Sustainable" kısmına kadar al
                            if 'Related Sustainable' in content:
                                content = content.split('Related Sustainable')[0]
                            details['description'] = content.strip()
                            break

            # 3. LEARNING OUTCOMES - Farklı formatları destekle
            outcomes_found = False
            for table in all_tables:
                if outcomes_found:
                    break
                rows = table.find_all('tr')
                for i, row in enumerate(rows):
                    cells = row.find_all('td')
                    if len(cells) >= 2:
                        header = cells[0].get_text(strip=True)
                        if 'Learning Outcome' in header:
                            content = cells[1].get_text(strip=True)

                            # FORMAT 1: Bullet points (• veya *) ile ayrılmış
                            # HTML'de <li> olarak gelebilir veya düz metinde * ile
                            bullets = cells[1].find_all('li')
                            if bullets:
                                # <li> tag'leri varsa onları kullan
                                for bullet in bullets:
                                    text = bullet.get_text(strip=True)
                                    if len(text) > 10:
                                        details['learning_outcomes'].append(text)
                                outcomes_found = True
                                break

                            # FORMAT 2: Metin içinde * veya • karakterleri varsa
                            elif '*' in content or '•' in content:
                                # * veya • ile başlayan satırları bul
                                lines = content.split('\n')
                                current_outcome = ""

                                for line in lines:
                                    line = line.strip()
                                    if not line:
                                        continue

                                    # Yeni bullet point başlıyor mu?
                                    if line.startswith('*') or line.startswith('•'):
                                        # Önceki outcome'u kaydet
                                        if current_outcome:
                                            details['learning_outcomes'].append(current_outcome.strip())
                                        # Yeni outcome başlat (bullet'i kaldır)
                                        current_outcome = line.lstrip('*•').strip()
                                    elif current_outcome:
                                        # Devam eden satır
                                        current_outcome += " " + line

                                # Son outcome'u kaydet
                                if current_outcome:
                                    details['learning_outcomes'].append(current_outcome.strip())
                                outcomes_found = True
                                break

                            # FORMAT 3: Numaralı liste (1., 2., 3. veya 1) 2) 3))
                            elif re.search(r'\n\d+[\.\)]\s+', content):
                                lines = content.split('\n')
                                current_outcome = ""

                                for line in lines:
                                    line = line.strip()
                                    if not line:
                                        continue

                                    # Yeni numaralı satır mı?
                                    if re.match(r'^\d+[\.\)]\s+', line):
                                        if current_outcome:
                                            details['learning_outcomes'].append(current_outcome.strip())
                                        current_outcome = re.sub(r'^\d+[\.\)]\s+', '', line)
                                    elif current_outcome:
                                        current_outcome += " " + line

                                if current_outcome:
                                    details['learning_outcomes'].append(current_outcome.strip())
                                outcomes_found = True
                                break

                            # FORMAT 4: Virgülle ayrılmış AMA satır başı yok (EEE 471 formatı)
                            # "Explain...,Tell...,Express..." gibi
                            # SADECE yeni satır yoksa ve çok fazla virgül varsa kullan
                            elif '\n' not in content and content.count(',') >= 3:
                                # Virgülle ayır
                                parts = content.split(',')
                                for part in parts:
                                    part = part.strip()
                                    # "The students who..." gibi başlıkları atla
                                    if len(part) > 15 and not part.endswith(';'):
                                        details['learning_outcomes'].append(part)

                                if details['learning_outcomes']:
                                    outcomes_found = True
                                    break

            # 4. WEEKLY TOPICS - "Week" ve "Subjects" sütunları olan tabloyu bul
            topics_found = False
            for table in all_tables:
                if topics_found:
                    break

                rows = table.find_all('tr')
                if len(rows) < 2:
                    continue

                # Header satırını kontrol et
                first_row = rows[0]
                header_cells = first_row.find_all(['th', 'td'])
                header_text = ' '.join([h.get_text(strip=True) for h in header_cells])

                # "Week" ve "Subjects" içeren tablo mı?
                if 'Week' in header_text and 'Subject' in header_text:
                    # Veri satırlarını işle
                    for row in rows[1:]:
                        cells = row.find_all('td')
                        if len(cells) >= 2:
                            week_text = cells[0].get_text(strip=True)
                            topic_text = cells[1].get_text(strip=True)

                            # Geçerli hafta numarası mı kontrol et
                            if week_text and topic_text:
                                # Sadece sayı içeren veya "Week 1" gibi formatları kabul et
                                week_match = re.search(r'\d+', week_text)
                                if week_match:
                                    week_num = week_match.group()
                                    # Çok uzun topic'leri kısalt ama tamamını al
                                    if len(topic_text) > 500:
                                        topic_text = topic_text[:500] + "..."

                                    details['weekly_topics'].append({
                                        'week': week_num,
                                        'topic': topic_text
                                    })

                    if details['weekly_topics']:
                        topics_found = True

            return details

        except Exception as e:
            print(f"  Error fetching details from {course_url}: {e}")
            return {
                'objectives': '',
                'description': '',
                'learning_outcomes': [],
                'weekly_topics': []
            }

    def scrape_department(self, department_key, fetch_details=True):
        """Bir bölümün tüm ders bilgilerini çeker"""
        print(f"\n{'=' * 60}")
        print(f"Scraping {self.departments[department_key]['name']}...")
        print(f"{'=' * 60}\n")

        dept = self.departments[department_key]

        # Müfredat sayfasını çek
        soup = self.get_curriculum_page(department_key)
        if not soup:
            print(f"Failed to fetch curriculum page!")
            return []

        # Ders listesini çıkar
        courses = self.parse_curriculum_table(
            soup,
            dept['name'],
            dept['code'],
            dept['curr_type']
        )

        print(f"Found {len(courses)} courses")

        if len(courses) == 0:
            print("WARNING: No courses found! Check if URL or parsing is correct.")
            return []

        # Her ders için detay bilgilerini çek
        if fetch_details:
            print("Fetching course details...")
            successful_details = 0
            for i, course in enumerate(courses):
                print(f"  [{i + 1}/{len(courses)}] {course['course_code']} - {course['course_name']}", end='')
                details = self.get_course_details(course['detail_link'])
                course.update(details)

                # Detay başarı kontrolü
                if details['objectives'] or details['learning_outcomes'] or details['weekly_topics']:
                    successful_details += 1
                    print(" ✓")
                else:
                    print(" ⚠️ (no details)")

                time.sleep(0.5)  # Rate limiting

            print(
                f"\nDetail fetch success rate: {successful_details}/{len(courses)} ({100 * successful_details / len(courses):.1f}%)")

        return courses

    def scrape_all_departments(self, fetch_details=True):
        """Tüm mühendislik bölümlerini scrape eder"""
        all_data = {}

        for dept_key in self.departments.keys():
            courses = self.scrape_department(dept_key, fetch_details)
            all_data[dept_key] = {
                'department_name': self.departments[dept_key]['name'],
                'courses': courses,
                'total_courses': len(courses)
            }
            time.sleep(1)  # Bölümler arası bekleme

        return all_data

    def save_to_json(self, data, filename='iue_courses.json'):
        """Veriyi JSON dosyasına kaydeder"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n✓ Data saved to {filename}")

    def generate_dataset_statistics(self, data):
        """Toplanan verinin istatistiklerini gösterir"""
        print("\n" + "=" * 60)
        print("DATASET STATISTICS")
        print("=" * 60)

        total_courses = 0
        for dept_key, dept_data in data.items():
            print(f"\n{dept_data['department_name']}:")
            print(f"  Total Courses: {dept_data['total_courses']}")

            mandatory = sum(1 for c in dept_data['courses'] if c['type'] == 'Mandatory')
            elective = sum(1 for c in dept_data['courses'] if c['type'] == 'Elective')

            print(f"  Mandatory: {mandatory}")
            print(f"  Elective: {elective}")

            total_ects = sum(c['ects'] for c in dept_data['courses'])
            print(f"  Total ECTS: {total_ects}")

            total_courses += dept_data['total_courses']

        print(f"\nTotal Courses Across All Departments: {total_courses}")


# KULLANIM ÖRNEĞİ
if __name__ == "__main__":
    scraper = IUECourseScraper()

    # Test: Önce sadece Software Engineering'i dene
    print("Testing with Software Engineering first...")
    test_courses = scraper.scrape_department('software_engineering', fetch_details=False)

    if len(test_courses) > 0:
        print(f"\n✓ Test successful! Found {len(test_courses)} courses.")
        print("\nStarting full scrape...")

        # Tüm bölümleri scrape et
        all_data = scraper.scrape_all_departments(fetch_details=True)

        # Veriyi kaydet
        scraper.save_to_json(all_data, 'iue_engineering_courses.json')

        # İstatistikleri göster
        scraper.generate_dataset_statistics(all_data)

        print("\n✓ Scraping completed successfully!")
    else:
        print("\n✗ Test failed! Please check the URL or HTML structure.")