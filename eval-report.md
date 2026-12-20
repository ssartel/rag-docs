Retrieval evaluation, k = 5. Questions with an answer: 16, without: 3.

| Mode | hit@1 | hit@5 | MRR |
|---|---|---|---|
| vector | 1.000 (16/16) | 1.000 (16/16) | 1.000 |
| text | 1.000 (16/16) | 1.000 (16/16) | 1.000 |
| hybrid | 1.000 (16/16) | 1.000 (16/16) | 1.000 |

Rank of the first chunk from the expected document (- if not in the first k):

| # | Question | Expected | vector | text | hybrid |
|---|---|---|---|---|---|
| 1 | How many vacation days do full-time employees get per year? | employee-handbook.md | 1 | 1 | 1 |
| 2 | Until when can I use vacation days carried over from last year? | employee-handbook.md | 1 | 1 | 1 |
| 3 | How many days per week can I work from home? | employee-handbook.md | 1 | 1 | 1 |
| 4 | Can I work from another country, and for how long? | employee-handbook.md | 1 | 1 | 1 |
| 5 | Do I need a doctor's note if I'm sick for two days? | employee-handbook.md | 1 | 1 | 1 |
| 6 | Who has to approve an expense of 500 EUR? | expense-policy.md | 1 | 1 | 1 |
| 7 | What is the hotel limit per night in Vienna? | expense-policy.md | 1 | 1 | 1 |
| 8 | What is the deadline for submitting an expense claim? | expense-policy.md | 1 | 1 | 1 |
| 9 | When is a taxi ride reimbursed? | expense-policy.md | 1 | 1 | 1 |
| 10 | How quickly must a lost laptop be reported? | it-security-policy.md | 1 | 1 | 1 |
| 11 | Which systems require multi-factor authentication? | it-security-policy.md | 1 | 1 | 1 |
| 12 | Can I paste customer data into a public AI chatbot? | it-security-policy.md | 1 | 1 | 1 |
| 13 | What is the minimum password length? | it-security-policy.md | 1 | 1 | 1 |
| 14 | How long is the probation period? | onboarding-guide.md | 1 | 1 | 1 |
| 15 | What does the onboarding buddy do? | onboarding-guide.md | 1 | 1 | 1 |
| 16 | What time does the first day start? | onboarding-guide.md | 1 | 1 | 1 |

Best cosine similarity in vector mode:

| # | Question | Answer in the documents | Best similarity |
|---|---|---|---|
| 1 | How many vacation days do full-time employees get per year? | yes | 0.728 |
| 2 | Until when can I use vacation days carried over from last year? | yes | 0.744 |
| 3 | How many days per week can I work from home? | yes | 0.694 |
| 4 | Can I work from another country, and for how long? | yes | 0.651 |
| 5 | Do I need a doctor's note if I'm sick for two days? | yes | 0.666 |
| 6 | Who has to approve an expense of 500 EUR? | yes | 0.716 |
| 7 | What is the hotel limit per night in Vienna? | yes | 0.615 |
| 8 | What is the deadline for submitting an expense claim? | yes | 0.746 |
| 9 | When is a taxi ride reimbursed? | yes | 0.627 |
| 10 | How quickly must a lost laptop be reported? | yes | 0.677 |
| 11 | Which systems require multi-factor authentication? | yes | 0.676 |
| 12 | Can I paste customer data into a public AI chatbot? | yes | 0.538 |
| 13 | What is the minimum password length? | yes | 0.653 |
| 14 | How long is the probation period? | yes | 0.732 |
| 15 | What does the onboarding buddy do? | yes | 0.726 |
| 16 | What time does the first day start? | yes | 0.669 |
| 17 | What is the company's parental leave policy? | no | 0.514 |
| 18 | Who won the football world cup in 2022? | no | 0.261 |
| 19 | How do I configure the office printer? | no | 0.496 |

Lowest with an answer: 0.538. Highest without: 0.514.
