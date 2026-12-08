\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{cwtemplate}[LaTeX class for coursework]

\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[11pt, a4paper]{article}

% Packages
\RequirePackage{ifthen}
\RequirePackage{fullpage}
\RequirePackage[numbers, sort&compress]{natbib}
\RequirePackage{amsmath, amsfonts, amssymb}
\RequirePackage[colorlinks=true,allcolors=blue]{hyperref}
\RequirePackage{parskip}
\RequirePackage{graphicx}
\RequirePackage{url}
\usepackage{enumitem}

\def\authors#1{\gdef\@authors{#1}}
\def\github#1{\gdef\@github{#1}}
% \def\bibfile#1{\gdef\@bibfile{#1}}


%define title page layout
\renewcommand{\maketitle}{%
  \thispagestyle{empty}
  \null\vfill
  \begin{center}
    { \huge {{\@title}} \par}
    {\Large \vspace*{10mm} \@authors \par}
    {\Large \today \par}
    {\Large \vspace*{40mm} Mathematical Modelling in Biology,\ Medicine,\ and Public Health \par}
    {\Large School of Engineering Mathematics and Technology \par}
    {\Large \vspace*{2mm} University of Bristol}
    \vspace*{5mm}
    \begin{figure}[h]
      \centering
      \includegraphics[height=0.75in]{UoB.pdf}
    \end{figure}
    \thispagestyle{empty}
  \end{center}
  \null\vfill
  \newpage
}

% define the declaration of AI use
\newenvironment{declaration}{
  \thispagestyle{empty}
  \begin{center}
    \vspace*{1.5cm}
    {\Large \bfseries Declaration of AI use}
  \end{center}
  \vspace{0.5cm}
}

% define the bibliography style
\bibliographystyle{unsrtnat}
