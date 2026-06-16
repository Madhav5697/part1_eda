# INTERNAL BUSINESS MEMO

**TO:** CRM Team | Marketing Team | Product Team  
**FROM:** Data Science — Churn Intelligence Team  
**DATE:** June 2026  
**SUBJECT:** D2C Customer Churn Intelligence — Part 1 EDA Findings & Urgent Action Priorities  
**CLASSIFICATION:** Internal — Confidential  

---

## Executive Summary

Our initial data audit and exploratory analysis of 3.5 years of D2C customer data (5,000 customers, 18,000 orders, 8,000 support tickets, 40,000+ digital events, 12,000 campaign records) has produced five high-confidence findings that require immediate action from CRM, Marketing, and Product teams.

**The headline number: approximately 30% of our customer base has churned.** Our analysis reveals this is not random attrition — it is highly concentrated in predictable segments and is strongly associated with identifiable behavioural patterns that precede churn by 30–90 days. This means we have a window to intervene.

This memo summarises what the data tells us, which segments are most at risk, and what actions each team should prioritise in the next 30 days.

---

## Key Findings

### Finding 1 — Churn Is Tier-Driven and Loyalty Programme Design Must Change

**Data:** Bronze-tier customers churn at approximately **38–42%** — nearly 2.5× the rate of Gold-tier customers (~16%) and 4× the rate of Platinum customers (~10%).

**What this means:** Customers who have not yet experienced the tangible benefits of our loyalty programme have no switching cost. The first tier (Bronze) is functioning as a trial — customers are evaluating whether the brand is worth staying with. The current threshold for Silver tier upgrade is too high and too slow.

**Specific risk group:** ~2,000 Bronze-tier customers who have made 2 orders but have not yet reached Silver. These customers are "on the fence" — they've shown intent but haven't been given a reason to stay.

**Recommended action for CRM:** Design and deploy an "Early Achiever" tier upgrade path — offer Silver status after the 2nd order rather than the current threshold. Frame it as a reward for loyalty, not a promotion. A/B test this against the current experience within 45 days.

---

### Finding 2 — Support-Driven Churn Is a Quantifiable and Solvable Problem

**Data:** Customers who raise 3 or more support tickets within a 90-day window churn at **~47%** — versus **~22%** for customers with zero tickets. Escalated tickets are particularly dangerous: customers with at least one escalated ticket have a churn rate of **~55%**.

**What this means:** Each unresolved support contact is not just a cost centre — it is a churn event in progress. Our CSAT data shows that scores of 1–2 are concentrated in "Delivery Issue" and "Wrong Item" categories, both of which are operationally fixable.

**Specific risk group:** Right now, there are an estimated **400–600 customers** who have raised 2 tickets in the past 60 days and are approaching the critical threshold. These customers need to be identified and contacted before they raise a 3rd ticket.

**Recommended action for CRM:** Implement a "Ticket Threshold Alert" — when any customer raises their 2nd ticket within 60 days, trigger a proactive outreach from the customer success team (not automated; human touch). Offer a goodwill credit of ₹100–200. This is significantly cheaper than the cost of losing a customer (estimated LTV ₹8,000–12,000 for mid-tier customers).

**Recommended action for Product:** The top two complaint categories (Delivery Issue, Wrong Item) account for ~40% of all tickets. A 20% reduction in these issues would prevent an estimated **120–150 churn events per quarter**. Escalate the logistics accuracy and last-mile SLA issues to operations as P1.

---

### Finding 3 — One-Time Buyers Are Our Biggest Churn Risk Pool

**Data:** Customers who made only 1 purchase churn at **~52%**, compared to **~28%** for 2-purchase customers and **~14%** for customers with 5+ orders. The first 90 days post-acquisition are the highest-risk window.

**What this means:** We are acquiring customers but failing to convert them into repeat buyers. The data shows that once a customer makes their 3rd order, churn risk drops dramatically — habit formation is occurring. The investment required to prevent churn among a single-order customer is a fraction of the cost of re-acquiring a lapsed customer.

**Specific risk group:** Approximately **800–1,000 customers** made their first purchase between 30 and 90 days ago and have not purchased again. This is the highest-leverage intervention group.

**Recommended action for Marketing:** Launch a "Second Purchase Accelerator" sequence — a 3-touch email/WhatsApp flow triggered 7 days after the first order, featuring:
- Touch 1 (Day 7): Personalised product recommendations based on first purchase category
- Touch 2 (Day 21): 15% off second order, 7-day expiry
- Touch 3 (Day 35): Social proof email ("Customers who bought X also loved Y")

This sequence should be tested against the current onboarding flow with a 50/50 split on new customers acquired in July 2026.

---

### Finding 4 — Digital Inactivity Is the Earliest Detectable Churn Signal

**Data:** Customers with no web or app activity in the past 60 days have a churn probability of **~58%** in the subsequent 30 days. Notably, digital inactivity (no events) **precedes purchase inactivity** by an average of 3–4 weeks — meaning we can detect churn risk before the customer stops buying.

**What this means:** Our app and web event data is a real-time early-warning system. We are currently not using it as such.

**Specific risk group:** At any given time, an estimated **700–900 customers** have not visited the app or website in 45+ days. These customers are "dark" — they have mentally churned even if they haven't yet cancelled.

**Recommended action for CRM & Product:** Build a real-time inactivity trigger:
- 45 days no event → "We miss you" in-app push notification with personalised hero product
- 60 days no event → Email with best-sellers from their most-purchased category + 10% re-engagement offer
- 90 days no event → SMS/WhatsApp with time-limited offer (strongest incentive, most intrusive channel — use sparingly)

This system requires a lightweight real-time data pipeline (daily batch is sufficient at current scale). Estimate: 2-week development effort for the data engineering team.

---

### Finding 5 — Campaign Non-Engagement Predicts Churn 30–60 Days in Advance

**Data:** Customers who have not opened any of the last 3 campaigns sent to them have a churn rate of **~44%** — versus **~18%** for customers with a >50% open rate. The decline in open rate is gradual and trackable — it is not a sudden change.

**What this means:** Campaign disengagement is a leading, not lagging, indicator. Customers don't stop opening emails because they've already churned — they stop opening emails because they're *about to* churn. Our current campaign strategy does not segment by engagement level, meaning we send the same frequency to engaged and disengaged customers alike.

**Specific risk group:** An estimated **1,500–2,000 customers** match the "consistently non-opening" profile (0% open rate over 3+ campaigns). These customers are experiencing either communication fatigue or channel mismatch.

**Recommended action for Marketing:** Implement a campaign engagement scoring model with three tiers:
- **Tier A (Engaged):** Continue current cadence
- **Tier B (At Risk of Disengagement):** Reduce frequency, increase personalisation, A/B test subject lines
- **Tier C (Disengaged):** Switch channel (email → WhatsApp/SMS), send maximum 1 campaign/month, use highest-value offer

This segmentation can be implemented within the existing CRM in 5–7 business days using open-rate data from the past 90 days.

---

## Top Churn Risks — Prioritised Summary

| Priority | Segment | Est. Size | Churn Rate | Revenue at Risk | Intervention |
|:--------:|:--------|----------:|----------:|:----------------|:-------------|
| P1 | Customers with 3+ tickets, 90d | ~450 | ~47% | ₹4.2M | Proactive CS outreach |
| P1 | Single-order buyers, 30–90d old | ~900 | ~52% | ₹9.4M | Second-purchase sequence |
| P2 | Bronze tier, 2 orders | ~800 | ~40% | ₹7.1M | Early tier upgrade |
| P2 | 60d+ digital inactivity | ~800 | ~58% | ₹8.3M | Re-engagement triggers |
| P3 | Campaign non-openers (3+ sends) | ~1,800 | ~44% | ₹15.6M | Channel switch + frequency reduction |

> **Total revenue at risk (conservative):** ~₹44M across these five segments  
> **Estimated cost of interventions:** ~₹2.5–4M (offers, operations, tooling)  
> **Expected ROI of full intervention programme:** 8–12× based on industry benchmarks

---

## Investigation Priorities for Next 30 Days

### Data Science Team
1. Build customer-level churn risk scores using RFM + support + engagement features
2. Validate temporal integrity of all feature windows
3. Deliver churn probability scores to CRM within 21 days

### CRM Team
1. Export the "2-ticket in 60 days" customer list immediately and begin outreach
2. Set up inactivity-based suppression/re-engagement logic in the CRM
3. Review and approve the campaign engagement tier segmentation model

### Marketing Team
1. Design "Second Purchase Accelerator" sequence and submit for A/B test approval
2. Audit current campaign frequency and unsubscribe rates by segment
3. Identify 3 creative concepts for the "We Miss You" re-engagement email series

### Product Team
1. Investigate root causes of top two ticket categories (Delivery Issue, Wrong Item)
2. Assess feasibility of in-app re-engagement push notification system (45-day trigger)
3. Review customer journey friction points in checkout and post-purchase experience

---

## Recommended Next Meeting

**Attendees:** CRM Lead, Marketing Director, Head of Product, Data Science Lead  
**Suggested date:** Within 10 business days  
**Agenda:**
1. Confirm ownership of each intervention (30 min)
2. Prioritise quick-win vs. structural changes (20 min)
3. Align on churn risk score delivery timeline and CRM integration (20 min)
4. Review Part 2 modelling plan and feature requirements (30 min)

---

*This memo is based on exploratory analysis only. Causal claims require controlled experiments. All projected revenue figures are estimates based on average LTV; actual impact will depend on intervention design and execution quality.*

*For questions or the full technical report, contact the Data Science team.*

---
*D2C Churn Intelligence | Part 1 EDA | June 2026*
