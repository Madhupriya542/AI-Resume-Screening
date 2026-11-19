import os
import unittest
from io import BytesIO

os.environ["DATABASE_URL"] = "sqlite:///:memory:"

from app import app, db, JobApplication, JobPosting


class AppTestCase(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()
        with app.app_context():
            db.drop_all()
            db.create_all()

    def tearDown(self):
        with app.app_context():
            db.session.remove()
            db.drop_all()

    def test_public_routes(self):
        for path in ("/", "/jobs", "/upload", "/jobs/new", "/analytics", "/test"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)

    def test_create_job_and_filter(self):
        response = self.client.post(
            "/jobs/new",
            data={
                "title": "Python Developer",
                "description": "Build Flask services.",
                "skills_required": "python, flask",
                "experience_required": "2 years",
            },
            follow_redirects=False,
        )
        self.assertEqual(response.status_code, 302)

        response = self.client.get("/jobs?q=python")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Python Developer", response.data)

    def test_reject_non_pdf_upload(self):
        response = self.client.post(
            "/upload",
            data={"resume": (BytesIO(b"not a pdf"), "resume.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Only PDF resume files", response.data)

    def test_apply_to_job_persists_application(self):
        with app.app_context():
            job = JobPosting(
                title="Data Engineer",
                description="Build pipelines.",
                skills_required="python, sql",
                experience_required="3 years",
            )
            db.session.add(job)
            db.session.commit()
            job_id = job.id

        response = self.client.post(
            f"/jobs/{job_id}/apply",
            data={
                "resume_filename": "candidate.pdf",
                "candidate_email": "candidate@example.com",
                "candidate_phone": "+1234567890",
                "score": "88.5",
            },
        )
        self.assertEqual(response.status_code, 302)

        with app.app_context():
            application = db.session.execute(db.select(JobApplication)).scalar_one()
            self.assertEqual(application.job_id, job_id)
            self.assertEqual(application.score, 88.5)


if __name__ == "__main__":
    unittest.main()
