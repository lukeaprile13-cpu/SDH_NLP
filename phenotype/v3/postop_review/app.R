# =====================================================================
# POST-OP CT REVIEW - 2. SHINY APP   (run inside GEMINI's RStudio; nothing leaves GEMINI)
# Reads postop_review_sample.csv (from a_make_sample.py), shows one report at a time, saves every answer
# to postop_review_labels_<reviewer>.csv straight away, so you can stop and come back any time.
# You never see what the rule decided.
#
# Run:  shiny::runApp("path/to/postop_review/app.R")   (packages: shiny only)
# =====================================================================
library(shiny)

DIR <- "/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2/postop_review"   # change if your OUT is elsewhere
if (nzchar(Sys.getenv("POSTOP_REVIEW_DIR"))) DIR <- Sys.getenv("POSTOP_REVIEW_DIR")
SAMPLE <- file.path(DIR, "postop_review_sample.csv")

# words highlighted to help reading. ALL surgery-type words are highlighted, negated or not,
# so the colour does not tell you the rule's answer.
HIGHLIGHT <- paste0("(burr[- ]?holes?|cranio\\w*|craniecto\\w*|post[- ]?op\\w*|post[- ]?surg\\w*|bone flap|drains?|",
                    "catheters?|evacuat\\w*|pneumoceph\\w*|staples?|surg\\w*|operat\\w*|planning|navigation|stealth|",
                    "pre[- ]?op\\w*|shunts?)")

QUESTIONS <- list(
  postop = list("1. Was this scan taken AFTER surgery for this intracranial bleed (this admission / recent)?",
                c("Yes - post-op" = "yes", "No - pre-op / no recent surgery" = "no", "Unsure" = "unsure")),
  old = list("2. Does it mention OLD / remote cranial surgery (e.g. craniotomy years ago)?",
             c("Yes" = "yes", "No" = "no", "Unsure" = "unsure")),
  planning = list("3. Is it a surgical planning / navigation (stealth) scan?",
                  c("Yes" = "yes", "No" = "no", "Unsure" = "unsure")),
  baseline = list("4. Could this scan be used to describe the bleed AS THE PATIENT ARRIVED?",
                  c("Yes" = "yes", "No" = "no", "Unsure" = "unsure"))
)

mark <- function(txt) {
  txt <- htmltools::htmlEscape(txt)
  txt <- gsub(HIGHLIGHT, "<mark>\\1</mark>", txt, ignore.case = TRUE, perl = TRUE)
  HTML(gsub("\n", "<br>", txt))
}

ui <- fluidPage(
  tags$head(tags$style(HTML("
    .report {white-space: normal; font-family: Georgia, serif; font-size: 15px; line-height: 1.55;
             background: #fafafa; border: 1px solid #ddd; border-radius: 6px; padding: 14px; max-height: 62vh; overflow-y: auto;}
    mark {background: #fff2a8; padding: 0 2px;}
    .meta {color: #666; margin-bottom: 6px;}"))),
  titlePanel("Post-op CT review"),
  sidebarLayout(
    sidebarPanel(width = 4,
      textInput("reviewer", "Your initials", ""),
      uiOutput("progress"),
      radioButtons("postop", QUESTIONS$postop[[1]], QUESTIONS$postop[[2]], selected = character(0)),
      radioButtons("old", QUESTIONS$old[[1]], QUESTIONS$old[[2]], selected = character(0)),
      radioButtons("planning", QUESTIONS$planning[[1]], QUESTIONS$planning[[2]], selected = character(0)),
      radioButtons("baseline", QUESTIONS$baseline[[1]], QUESTIONS$baseline[[2]], selected = character(0)),
      textAreaInput("note", "Note (optional, no patient details)", "", rows = 2),
      fluidRow(
        column(4, actionButton("prev", "< Back")),
        column(8, actionButton("save", "Save and next >", class = "btn-primary"))),
      br(), checkboxInput("hl", "Highlight surgery-type words", TRUE),
      checkboxInput("skipdone", "Jump to the next unlabelled report", TRUE)
    ),
    mainPanel(width = 8,
      uiOutput("meta"),
      uiOutput("report"))
  )
)

server <- function(input, output, session) {
  smp <- read.csv(SAMPLE, stringsAsFactors = FALSE, check.names = FALSE)
  i <- reactiveVal(1)
  labels <- reactiveVal(NULL)

  lab_file <- reactive({
    req(nzchar(input$reviewer))
    file.path(DIR, paste0("postop_review_labels_", gsub("[^A-Za-z0-9]", "", toupper(input$reviewer)), ".csv"))
  })

  # load this reviewer's saved answers and go to the first unlabelled report
  observeEvent(lab_file(), {
    f <- lab_file()
    lb <- if (file.exists(f)) read.csv(f, stringsAsFactors = FALSE) else
      data.frame(review_id = character(), postop = character(), old = character(), planning = character(),
                 baseline = character(), note = character(), saved_at = character())
    labels(lb)
    todo <- which(!smp$review_id %in% lb$review_id)
    i(if (length(todo)) todo[1] else nrow(smp))
  })

  # show saved answers when you go back to a report
  observe({
    lb <- labels(); id <- smp$review_id[i()]
    r <- if (!is.null(lb)) lb[lb$review_id == id, ] else NULL
    for (q in names(QUESTIONS))
      updateRadioButtons(session, q, selected = if (!is.null(r) && nrow(r)) r[[q]][1] else character(0))
    updateTextAreaInput(session, "note", value = if (!is.null(r) && nrow(r)) r$note[1] else "")
  })

  output$progress <- renderUI({
    n <- if (is.null(labels())) 0 else sum(smp$review_id %in% labels()$review_id)
    tags$p(tags$b(sprintf("Report %d of %d", i(), nrow(smp))), sprintf(" | labelled: %d", n))
  })
  output$meta <- renderUI({
    r <- smp[i(), ]
    tags$div(class = "meta", sprintf("%s  |  scan name: %s", r$review_id, r$ct_name))   # timing hidden: judge the text only
  })
  output$report <- renderUI({
    txt <- smp$report[i()]
    tags$div(class = "report", if (isTRUE(input$hl)) mark(txt) else HTML(gsub("\n", "<br>", htmltools::htmlEscape(txt))))
  })

  observeEvent(input$save, {
    if (!nzchar(input$reviewer)) { showNotification("Enter your initials first.", type = "error"); return() }
    if (is.null(input$postop)) { showNotification("Answer question 1 at least.", type = "error"); return() }
    val <- function(x) if (is.null(x)) "" else x
    row <- data.frame(review_id = smp$review_id[i()], postop = input$postop, old = val(input$old),
                      planning = val(input$planning), baseline = val(input$baseline),
                      note = gsub("[\r\n]+", " ", input$note), saved_at = format(Sys.time(), "%Y-%m-%d %H:%M:%S"))
    lb <- labels(); lb <- rbind(lb[lb$review_id != row$review_id, ], row)
    write.csv(lb, lab_file(), row.names = FALSE)           # saved after every report
    labels(lb)
    nxt <- if (isTRUE(input$skipdone)) which(!smp$review_id %in% lb$review_id) else integer()
    if (length(nxt)) i(nxt[1]) else if (i() < nrow(smp)) i(i() + 1) else
      showNotification("All reports labelled. Run b_score.py.", type = "message", duration = NULL)
  })
  observeEvent(input$prev, if (i() > 1) i(i() - 1))
}

shinyApp(ui, server)
