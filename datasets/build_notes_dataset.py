"""Write datasets/counselling_notes.csv, the labelled sentences for the NLP topic model."""
import csv
import os

NOTES = {
"Academic": """I am not able to understand mathematics and I failed the internal test
My marks went down this semester and I need help with two subjects
Student struggles with programming concepts and asked for extra classes
Failed in three papers and is afraid of the arrear exam
The syllabus is moving too fast and I cannot follow the lectures
Low score in the model exam, remedial coaching suggested
Finds the engineering drawing subject very difficult
I have two backlogs and do not know how to prepare for them
Needs subject notes and previous question papers for the semester exam
Weak in basics of physics, asked the tutor for doubt clearing sessions
I studied hard but still scored below pass mark in the test
Student wants help with English writing for the exam
Laboratory record is fine but theory marks are poor
Cannot solve problems in circuit theory, needs a tutor
My grade dropped a lot after the second internal
Requested remedial classes for data structures
Has difficulty understanding the teaching language in class
I am worried that I will not clear my arrears this time
Performance in unit tests is falling every month
Student does not know how to plan revision for five subjects
The project topic is too hard and I need guidance from faculty
Could not finish the exam paper in time and lost marks
Asked for simpler explanation of thermodynamics topics
Result was poor in the practical exam because of weak concepts
I need someone to teach me statistics from the beginning""",
"Attendance": """I live far away and the bus is always late so I miss the first hour
Student was absent for six days without informing the mentor
Attendance is below the required percentage and may be detained
I could not come to college last week because I went to my native place
Missed many morning classes due to travel distance
Parent informed that the student will return to class on Monday
Regularly absent on Fridays and Saturdays
There is no direct bus from my village to the college
Asked for leave again, already used all permitted leave
Student comes late every day and loses the first period attendance
I was not able to attend classes for two weeks
Attendance shortage letter was sent to the guardian
Skipped the afternoon laboratory sessions this month
I joined college late so my attendance percentage is low
Student promised to attend all classes from next week
Continuous absence noticed after the festival holidays
The train timing changed and I reach only after ten
Wants attendance condonation for the days he was away
Mentor called because she did not come to college since Tuesday
Hostel vacated, daily travel is now three hours
I missed classes because I had to attend a family function
Present only eleven days out of twenty two this month
Needs a bus pass to come to college on time
Leaves the campus after lunch and misses the last classes
Attendance has to improve before the hall ticket is issued""",
"Financial": """My father lost his job and we cannot pay the tuition fee now
Student asked for more time to pay the pending fees
I need information about the scholarship application
Family income is low and the exam fee is not paid
Working part time in a shop at night to pay college fees
Wants to pay the fee in three instalments
The scholarship amount has not been credited to my bank account
Cannot buy the textbooks and calculator because of money problems
Education loan was rejected by the bank
Hostel fee is overdue and the family is unable to pay
Parents are daily wage workers and find the bus fee costly
Requested a fee concession letter from the principal
I may have to stop my studies because we do not have money
Referred to the scholarship cell for financial assistance
Student has unpaid dues from the last two semesters
Our crop failed this year so the fee payment will be delayed
Needs help to fill the government scholarship form
I do not have a laptop and my family cannot afford one
Asked the accounts office to remove the late fee fine
Older brother is paying the fees but his salary is delayed
Loan instalments at home make it hard to pay for college
Wants a paid internship to support education expenses
The income certificate for the scholarship is not ready
Money for food and travel is a problem this month
Bank asked for documents to release the education loan""",
"Personal and wellbeing": """I feel very stressed and cannot sleep before exams
Student looks worried and does not talk with friends
There are problems at home and I cannot concentrate
I feel lonely in the hostel and miss my family
Mother is in hospital and the student is taking care of her
He is under pressure from his family about his future
I was sick with fever for many days and still feel weak
Student is anxious about speaking in front of the class
I had a fight with my roommate and want to change my room
Feels homesick since joining the first year
Death in the family, needs time and emotional support
I am always tired and have headaches
She said she has nobody to talk to in college
Parents are separating and it is affecting me a lot
Lost confidence after comparing himself with others
Some seniors are making fun of me and I feel bad
Referred to the college counsellor for emotional support
I have a health problem and need regular treatment
Student cried during the meeting and spoke about family tension
I get nervous and panic when I enter the exam hall
Taking care of younger siblings after college every day
Recovering from an accident and needs rest
I feel nobody understands my situation
Student is finding it hard to adjust to a new city
Worry about my father's illness keeps me awake""",
"Engagement": """I am not interested in this course and want to change my branch
Student does not log in to the learning portal
Never takes part in class discussion or group work
I joined this department because of my parents, not by choice
Spends most of the day on mobile games
Does not submit assignments even after reminders
Has not visited the library this semester
I do not see how this course will help me get a job
Shows no interest in club activities or events
Student sits at the last bench and does not take notes
I feel bored in class and lose focus quickly
Assignments are copied and submitted late
Not motivated to study, wants to start a business
Has not opened the online course videos
I would rather learn design than engineering
Student avoids group projects and seminars
Lacks a clear goal after graduation
Rarely asks questions and looks distracted
I keep postponing my assignments until the last day
Participation in class is very low
Wants career guidance because he is unsure about this field
Uses the phone during lectures and does not listen
Did not register for the workshop or the hackathon
I forget to submit online quizzes on the portal
Suggested joining the coding club to build interest""",
"Progress": """Student has improved a lot and attends every class now
Marks increased in the second internal test, good work
Thank you, the remedial classes really helped me
All pending assignments are now submitted
Cleared two arrears in the last exam
The scholarship was approved and the fee is paid
I feel much better and more confident now
Follow up completed, no further support needed
Attendance rose to ninety percent this month
She is participating actively in the study group
The mentor meetings are useful and I am doing well
Student is regular and on track for the final exam
Problem is solved, case can be closed
He won a prize in the project expo
My grades are better after the peer mentoring
Good improvement seen in laboratory work
Parents are happy with the progress this term
I have caught up with all my subjects
Student completed the action plan successfully
Settled well in the hostel and made new friends
I finished my backlog papers and passed all subjects
Performance is steady and there are no concerns
Doing well in class and helping other students
The new study plan is working for me
Teacher reports excellent progress since last meeting""",
}

if __name__ == "__main__":
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counselling_notes.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "topic"])
        for topic, block in NOTES.items():
            writer.writerows((line.strip(), topic) for line in block.splitlines())
    print("Saved", path)
